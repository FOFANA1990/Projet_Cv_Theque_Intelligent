"""
payments.py
-----------
Paiement des frais de dépôt d'une mission (Stripe Checkout).

Flux :
  1. Le recruteur soumet sa mission -> la mission est enregistrée avec le statut
     "paiement_en_attente" (invisible pour l'admin) et une session Stripe Checkout est créée.
  2. Il paie sur la page Stripe (carte bancaire).
  3. Stripe prévient le serveur (webhook) -> la mission passe à "en_attente"
     (soumise) et l'accusé de réception est envoyé.
  4. Filet de sécurité : /espace interroge Stripe directement pour les paiements
     encore en attente (au cas où le webhook serait en retard ou mal configuré).

Le montant est TOUJOURS calculé côté serveur à partir du type d'engagement.
"""

import logging
import time
import unicodedata
import urllib.request
import uuid
from html import escape
from datetime import datetime, timezone

import stripe
from fastapi import APIRouter, BackgroundTasks, Depends, Header, HTTPException, Request
from sqlalchemy import DateTime, ForeignKey, Integer, String, func
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, Session, mapped_column

from auth import Compte, get_current_compte, nom_expediteur, send_mail
from config import settings
from database import Base, SessionLocal, get_db
from models import Mission

logger = logging.getLogger(__name__)

STATUT_IMPAYE = "paiement_en_attente"
STATUT_SOUMISE = "en_attente"

PIED_PAR_DEFAUT = (
    "WizeTech S.à r.l. — 14-16, Avenue Pasteur, L-2310 Luxembourg — Tél. : +33 8 92 97 61 74 — "
    "contact@wizetech.lu — TVA : LU37524925"
)

# Tarifs en centimes d'euro (frais de dépôt, selon le type d'engagement).
TARIF_REGIE = 30000
TARIF_FORFAIT = 50000
TARIF_PRE_EMBAUCHE = 35000
TARIF_INDETERMINE = 20000


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode().lower()
    return s.strip()


def prix_centimes(engagement: str) -> int:
    e = _norm(engagement)
    if e.startswith("regie"):
        return TARIF_REGIE
    if e.startswith("forfait"):
        return TARIF_FORFAIT
    if "embauche" in e:
        return TARIF_PRE_EMBAUCHE
    return TARIF_INDETERMINE


class Paiement(Base):
    __tablename__ = "paiements"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    mission_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("missions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    montant_centimes: Mapped[int] = mapped_column(Integer, nullable=False)
    devise: Mapped[str] = mapped_column(String(10), default="eur", nullable=False)
    stripe_session_id: Mapped[str | None] = mapped_column(String(255), nullable=True, index=True)
    statut: Mapped[str] = mapped_column(String(30), default="en_attente", nullable=False)  # en_attente | paye
    date_creation: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=lambda: datetime.now(timezone.utc), nullable=False
    )
    date_paiement: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


def paiement_actif() -> bool:
    return bool(settings.PAIEMENT_ACTIF)


def stripe_configure() -> bool:
    return bool(settings.STRIPE_SECRET_KEY)


def creer_session_checkout(mission: Mission, paiement: Paiement) -> str:
    """Crée la session Stripe Checkout et retourne l'URL de paiement (appel bloquant)."""
    stripe.api_key = settings.STRIPE_SECRET_KEY
    base = settings.PUBLIC_BASE_URL.rstrip("/")
    session = stripe.checkout.Session.create(
        mode="payment",
        line_items=[{
            "quantity": 1,
            "price_data": {
                "currency": paiement.devise,
                "unit_amount": paiement.montant_centimes,
                "product_data": {"name": f"Frais de dépôt de mission — {mission.engagement or 'Non précisé'}"},
            },
        }],
        customer_email=mission.email_recruteur,
        invoice_creation={
            "enabled": True,
            "invoice_data": {"description": f"Frais de dépôt de mission — {mission.expertise}"[:500],
                "footer": (getattr(settings, "FACTURE_PIED", PIED_PAR_DEFAUT) or "")[:5000] or None,
            },
        },
        client_reference_id=str(mission.id),
        metadata={"mission_id": str(mission.id), "paiement_id": str(paiement.id)},
        success_url=f"{base}/espace?paiement=ok",
        cancel_url=f"{base}/espace?paiement=annule",
    )
    paiement.stripe_session_id = session.id
    return session.url


def finaliser_paiement(db: Session, paiement: Paiement) -> bool:
    """Marque le paiement comme payé et soumet la mission. Retourne True si c'est nouveau."""
    if paiement.statut == "paye":
        return False
    paiement.statut = "paye"
    paiement.date_paiement = datetime.now(timezone.utc)
    mission = db.get(Mission, paiement.mission_id)
    if mission is not None and mission.statut == STATUT_IMPAYE:
        mission.statut = STATUT_SOUMISE
    db.commit()
    return True


def recuperer_facture(session_id: str, tentatives: int = 6) -> dict | None:
    """
    Retourne {"numero", "pdf", "url"} de la facture Stripe liée à la session Checkout,
    ou None s'il n'y en a pas. Le PDF peut mettre quelques secondes à être généré.
    """
    stripe.api_key = settings.STRIPE_SECRET_KEY
    for i in range(tentatives):
        session = stripe.checkout.Session.retrieve(session_id, expand=["invoice"])
        facture = session.get("invoice") if hasattr(session, "get") else getattr(session, "invoice", None)
        if not facture or isinstance(facture, str):
            return None
        if getattr(facture, "invoice_pdf", None):
            return {"numero": facture.number or "", "pdf": facture.invoice_pdf, "url": facture.hosted_invoice_url or ""}
        if i < tentatives - 1:
            time.sleep(2)
    return None


def _telecharger(url: str) -> bytes | None:
    try:
        with urllib.request.urlopen(url, timeout=20) as r:  # noqa: S310 - URL fournie par Stripe
            return r.read()
    except Exception:  # noqa: BLE001
        logger.exception("Téléchargement de la facture impossible")
        return None


def envoyer_email_paiement(paiement_id: uuid.UUID) -> None:
    """E-mail « paiement confirmé » : récapitulatif + facture en pièce jointe + liens (tâche de fond)."""
    db = SessionLocal()
    try:
        paiement = db.get(Paiement, paiement_id)
        mission = db.get(Mission, paiement.mission_id) if paiement else None
        if paiement is None or mission is None:
            return
        try:
            facture = recuperer_facture(paiement.stripe_session_id) if paiement.stripe_session_id else None
        except Exception:  # noqa: BLE001
            logger.exception("Lecture de la facture Stripe impossible")
            facture = None

        montant = f"{paiement.montant_centimes / 100:.2f}".replace(".", ",") + " €"
        nom = mission.nom_recruteur or ""
        lignes_texte = [
            f"Bonjour {nom},".strip(),
            "",
            f"Votre paiement de {montant} a bien été reçu et votre mission est soumise.",
            f"Société : {mission.societe}",
            f"Expertise recherchée : {mission.expertise}",
            f"Type d'engagement : {mission.engagement or '—'}",
            "",
            "Notre équipe revient vers vous sous deux jours ouvrés.",
            "",
            "Cordialement,",
            nom_expediteur(),
        ]
        lignes_html = [
            f"<p>Bonjour {escape(nom)},</p>",
            f"<p>Votre paiement de <b>{montant}</b> a bien été reçu et votre mission est soumise.</p>",
            f"<ul><li>Société : {escape(mission.societe)}</li><li>Expertise recherchée : {escape(mission.expertise)}</li>"
            f"<li>Type d'engagement : {escape(mission.engagement or '—')}</li></ul>",
        ]
        pieces = []
        if facture:
            lignes_texte += ["", f"Facture {facture['numero']} : {facture['pdf']}"]
            lignes_html.append(
                f'<p>Votre facture <b>{escape(facture["numero"])}</b> est jointe à ce message.<br>'
                f'<a href="{escape(facture["pdf"])}">Télécharger la facture (PDF)</a>'
                + (f' · <a href="{escape(facture["url"])}">Voir en ligne</a>' if facture["url"] else "")
                + "</p>"
            )
            contenu = _telecharger(facture["pdf"])
            if contenu:
                pieces.append((f"Facture-{facture['numero'] or 'mission'}.pdf", contenu, "application/pdf"))
        lignes_html.append("<p>Vous pouvez aussi retrouver votre facture à tout moment dans votre espace.</p><p>Notre équipe revient vers vous sous deux jours ouvrés.</p>"
                           f"<p>Cordialement,<br>{escape(nom_expediteur())}</p>")
        try:
            send_mail(
                mission.email_recruteur,
                "Paiement confirmé — votre mission est soumise" + (f" (facture {facture['numero']})" if facture else ""),
                "\n".join(lignes_texte), "".join(lignes_html), attachments=pieces,
            )
        except Exception:  # noqa: BLE001
            logger.exception("Envoi de l'e-mail de paiement impossible pour la mission %s", mission.id)
    finally:
        db.close()


def _planifier_email(background_tasks: BackgroundTasks, paiement: Paiement | None) -> None:
    if paiement is not None:
        background_tasks.add_task(envoyer_email_paiement, paiement.id)


router = APIRouter(prefix="/api/v1", tags=["Paiement"])


@router.post("/paiement/webhook", include_in_schema=False)
async def webhook_stripe(request: Request, background_tasks: BackgroundTasks, db: Session = Depends(get_db)):
    if not settings.STRIPE_WEBHOOK_SECRET:
        raise HTTPException(status_code=503, detail="Webhook non configuré.")
    payload = await request.body()
    signature = request.headers.get("stripe-signature", "")
    try:
        event = stripe.Webhook.construct_event(payload, signature, settings.STRIPE_WEBHOOK_SECRET)
    except Exception:  # signature invalide ou charge utile illisible
        raise HTTPException(status_code=400, detail="Signature invalide.")

    if event["type"] in ("checkout.session.completed", "checkout.session.async_payment_succeeded"):
        obj = event["data"]["object"]
        if obj.get("payment_status") == "paid":
            paiement = db.query(Paiement).filter(Paiement.stripe_session_id == obj["id"]).first()
            if paiement is not None and finaliser_paiement(db, paiement):
                _planifier_email(background_tasks, paiement)
    return {"recu": True}


def _mission_du_compte(db: Session, compte: Compte, mission_id: uuid.UUID) -> Mission:
    if compte.role != "recruteur":
        raise HTTPException(status_code=403, detail="Espace réservé aux recruteurs.")
    m = db.query(Mission).filter(Mission.id == mission_id, func.lower(Mission.email_recruteur) == compte.email).first()
    if m is None:
        raise HTTPException(status_code=404, detail="Mission introuvable.")
    return m


@router.post("/me/missions/{mission_id}/payer", summary="Obtenir un lien de paiement pour une mission impayée")
def payer_mission(mission_id: uuid.UUID, compte: Compte = Depends(get_current_compte), db: Session = Depends(get_db)):
    mission = _mission_du_compte(db, compte, mission_id)
    if mission.statut != STATUT_IMPAYE:
        raise HTTPException(status_code=409, detail="Cette mission est déjà réglée.")
    if not stripe_configure():
        raise HTTPException(status_code=503, detail="Paiement indisponible pour le moment.")
    paiement = Paiement(mission_id=mission.id, montant_centimes=prix_centimes(mission.engagement or ""))
    db.add(paiement)
    db.flush()
    try:
        url = creer_session_checkout(mission, paiement)
    except Exception as exc:  # noqa: BLE001
        db.rollback()
        logger.exception("Création de la session de paiement impossible")
        raise HTTPException(status_code=502, detail="Impossible de lancer le paiement pour le moment.") from exc
    db.commit()
    return {"checkout_url": url}


@router.post("/me/paiements/synchroniser", summary="Vérifie auprès de Stripe les paiements en attente du compte")
def synchroniser(background_tasks: BackgroundTasks, compte: Compte = Depends(get_current_compte), db: Session = Depends(get_db)):
    if compte.role != "recruteur" or not stripe_configure():
        return {"valides": 0}
    stripe.api_key = settings.STRIPE_SECRET_KEY
    en_attente = (
        db.query(Paiement)
        .join(Mission, Mission.id == Paiement.mission_id)
        .filter(Paiement.statut == "en_attente", Paiement.stripe_session_id.isnot(None),
                func.lower(Mission.email_recruteur) == compte.email)
        .all()
    )
    valides = 0
    for p in en_attente:
        try:
            session = stripe.checkout.Session.retrieve(p.stripe_session_id)
        except Exception:  # noqa: BLE001
            logger.exception("Lecture de la session Stripe %s impossible", p.stripe_session_id)
            continue
        if session.payment_status == "paid" and finaliser_paiement(db, p):
            valides += 1
            _planifier_email(background_tasks, p)
    return {"valides": valides}


@router.get("/me/missions/{mission_id}/facture", summary="Liens de téléchargement de la facture d'une mission payée")
def facture_mission(mission_id: uuid.UUID, compte: Compte = Depends(get_current_compte), db: Session = Depends(get_db)):
    mission = _mission_du_compte(db, compte, mission_id)
    paiement = (
        db.query(Paiement)
        .filter(Paiement.mission_id == mission.id, Paiement.statut == "paye")
        .order_by(Paiement.date_paiement.desc())
        .first()
    )
    if paiement is None or not paiement.stripe_session_id:
        raise HTTPException(status_code=404, detail="Aucune facture disponible pour cette mission.")
    try:
        facture = recuperer_facture(paiement.stripe_session_id, tentatives=3)
    except Exception as exc:  # noqa: BLE001
        logger.exception("Lecture de la facture Stripe impossible")
        raise HTTPException(status_code=502, detail="Facture momentanément indisponible, réessayez.") from exc
    if facture is None:
        raise HTTPException(status_code=404, detail="Aucune facture disponible pour cette mission.")
    return {"numero": facture["numero"], "pdf": facture["pdf"], "url": facture["url"]}