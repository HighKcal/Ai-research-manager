"""No shared login secret. Exact RP, cross-origin policy, UP+UV and registered keys."""

import secrets
from typing import Annotated, Literal

import jwt
from jwt import api_jws
from pydantic import Field
from webauthn import (
    generate_authentication_options,
    generate_registration_options,
    options_to_json,
    verify_authentication_response,
    verify_registration_response,
)
from webauthn.helpers import base64url_to_bytes, bytes_to_base64url
from webauthn.helpers.cose import COSEAlgorithmIdentifier
from webauthn.helpers.exceptions import WebAuthnException
from webauthn.helpers.structs import (
    AttestationFormat,
    AuthenticatorAttachment,
    AuthenticatorSelectionCriteria,
    PublicKeyCredentialDescriptor,
    ResidentKeyRequirement,
    UserVerificationRequirement,
)

from ..catalog import Input
from ..common import Problem, Record, decode, encode, require
from .config import Release

type Coordinate = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{43}$")]
ALGORITHMS = [COSEAlgorithmIdentifier.ECDSA_SHA_256]
UV = UserVerificationRequirement.REQUIRED


class InstallKey(Input):
    kty: Literal["EC"]
    crv: Literal["P-256"]
    x: Coordinate
    y: Coordinate


def verify_install(key: InstallKey, signature: str, challenge: str):
    try:
        public = jwt.PyJWK.from_dict(key.model_dump(), algorithm="ES256")
        proof = api_jws.decode_complete(signature, key=public, algorithms=["ES256"])
        require(
            proof["header"] == {"alg": "ES256"}
            and secrets.compare_digest(proof["payload"], challenge.encode()),
            "installation_required",
            403,
        )
    except jwt.PyJWTError, ValueError, TypeError, KeyError, OverflowError:
        raise Problem(403, "installation_required") from None


def registration(app: Release, handle: str, challenge: str) -> Record:
    return decode(
        options_to_json(
            generate_registration_options(
                rp_id=app.rp,
                rp_name="AIRM",
                user_id=base64url_to_bytes(handle),
                user_name="AIRM · 내 PC",
                challenge=base64url_to_bytes(challenge),
                timeout=90000,
                authenticator_selection=AuthenticatorSelectionCriteria(
                    authenticator_attachment=AuthenticatorAttachment.PLATFORM,
                    resident_key=ResidentKeyRequirement.REQUIRED,
                    require_resident_key=True,
                    user_verification=UV,
                ),
                supported_pub_key_algs=ALGORITHMS,
            )
        )
    )


def login(app: Release, installation: Record, challenge: str) -> Record:
    key = base64url_to_bytes(installation["credential_id"])
    return decode(
        options_to_json(
            generate_authentication_options(
                rp_id=app.rp,
                challenge=base64url_to_bytes(challenge),
                timeout=90000,
                allow_credentials=[PublicKeyCredentialDescriptor(id=key)],
                user_verification=UV,
            )
        )
    )


def check_client(credential: Record):
    require(len(encode(credential).encode()) <= 64 * 1024, "passkey", 403)
    client = decode(base64url_to_bytes(credential["response"]["clientDataJSON"]))
    require(
        isinstance(client, dict)
        and client.get("crossOrigin", False) is False
        and "topOrigin" not in client,
        "passkey",
        403,
    )


def verify_registration(app: Release, challenge: str, credential: Record) -> Record:
    try:
        check_client(credential)
        verified = verify_registration_response(
            credential=credential,
            expected_challenge=base64url_to_bytes(challenge),
            expected_rp_id=app.rp,
            expected_origin=app.origin,
            require_user_presence=True,
            require_user_verification=True,
            supported_pub_key_algs=ALGORITHMS,
        )
        require(verified.fmt == AttestationFormat.NONE and verified.user_verified, "passkey", 403)
        return {
            "id": bytes_to_base64url(verified.credential_id),
            "key": verified.credential_public_key.hex(),
            "counter": verified.sign_count,
        }
    except (
        WebAuthnException,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        OverflowError,
        RecursionError,
    ):
        # Untrusted CBOR, authenticator data and library diagnostics never enter a response or log.
        raise Problem(403, "passkey") from None


def verify_login(app: Release, challenge: str, installation: Record, credential: Record) -> int:
    try:
        check_client(credential)
        require(
            credential["id"] == installation["credential_id"]
            and credential["response"]["userHandle"] == installation["user_handle"],
            "passkey",
            403,
        )
        verified = verify_authentication_response(
            credential=credential,
            expected_challenge=base64url_to_bytes(challenge),
            expected_rp_id=app.rp,
            expected_origin=app.origin,
            credential_public_key=installation["public_key"],
            credential_current_sign_count=installation["sign_count"],
            require_user_verification=True,
        )
        require(
            verified.user_verified
            and bytes_to_base64url(verified.credential_id) == installation["credential_id"],
            "passkey",
            403,
        )
        return verified.new_sign_count
    except (
        WebAuthnException,
        ValueError,
        TypeError,
        KeyError,
        AttributeError,
        IndexError,
        OverflowError,
        RecursionError,
    ):
        raise Problem(403, "passkey") from None
