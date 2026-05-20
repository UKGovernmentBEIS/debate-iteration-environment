"""AWS Secrets Manager API key resolver.

Some deployments distribute LLM API access via the
`aws-secretsmanager://` URI scheme: instead of a plain bearer token,
the API key is an ARN of a secret in AWS Secrets Manager. This module
recognizes such URIs and resolves them into base64-encoded payloads
suitable for use as a bearer token against the upstream proxy.

Public entry points:
- `is_proxy_key(value)`: True if the value is an `aws-secretsmanager://` URI.
- `resolve_proxy_key(value, env_prefix)`: resolve the URI to a payload.
- `get_client_kwargs(env_prefix)`: read `{env_prefix}_BASE_URL` and
  `{env_prefix}_API_KEY` from the environment and return a kwargs dict
  suitable for passing to an LLM SDK client constructor. URIs are
  resolved automatically; plain API keys are left for the SDK to read
  from the env var directly.

Requires `boto3` (`pip install boto3`) only when an
`aws-secretsmanager://` URI is encountered. Plain API keys bypass
this module entirely, so most users do not need `boto3` installed.
"""

import json
import os
from base64 import b64encode

API_PROXY_PROTOCOL = "aws-secretsmanager://"

SESSION_NAME = "die_secrets_session"
TEMP_CRED_DURATION_SECONDS = 60 * 60

# Optional scoping for the inline `kms:Sign` permission. Set
# DIE_KMS_SIGN_KEY_ALIASES to a comma-separated list of KMS alias patterns
# (e.g. "alias/my-namespace/*,alias/other/*") to restrict signing to keys
# matching those aliases. If unset, `kms:Sign` is scoped by Resource only.
KMS_SIGN_ALIASES_ENV = "DIE_KMS_SIGN_KEY_ALIASES"


def is_proxy_key(value: str) -> bool:
    """Return True if the value is an `aws-secretsmanager://` URI."""
    return value.startswith(API_PROXY_PROTOCOL)


def get_api_key_for_proxy(value: str) -> str:
    """Resolve an `aws-secretsmanager://` URI into a bearer-token payload.

    Args:
        value: API key reference starting with `aws-secretsmanager://`.

    Returns:
        Base64-encoded payload to pass as the API key header.

    Raises:
        ImportError: If `boto3` is not installed.
        ValueError: If *value* doesn't start with the expected protocol.
    """
    if not value.startswith(API_PROXY_PROTOCOL):
        raise ValueError(
            f"Invalid API key value: {value}. "
            f"Must start with {API_PROXY_PROTOCOL}"
        )
    import boto3  # noqa: F401  (presence check; called via _get_temporary_credentials)

    secret_arn = value[len(API_PROXY_PROTOCOL):]
    credentials = _get_temporary_credentials(secret_arn)
    return _encode_payload(credentials, secret_arn)


def resolve_proxy_key(value: str, env_prefix: str) -> str:
    """Resolve an `aws-secretsmanager://` URI to a bearer-token payload.

    Raises:
        ImportError: If `boto3` is not available. The error message
            names `env_prefix` so the user knows which variable to set.
    """
    try:
        return get_api_key_for_proxy(value)
    except ImportError:
        raise ImportError(
            f"{env_prefix}_API_KEY is an AWS Secrets Manager URI but "
            f"`boto3` is not installed. Install boto3 (`pip install "
            f"boto3`) or set {env_prefix}_API_KEY to a plain API key."
        ) from None


def get_client_kwargs(env_prefix: str) -> dict:
    """Build SDK client kwargs from environment variables.

    Reads `{env_prefix}_BASE_URL` and `{env_prefix}_API_KEY`. If the API
    key is an `aws-secretsmanager://` URI, resolves it via
    `resolve_proxy_key` and sets the result as `api_key`. Plain API keys
    are left to the SDK to pick up from its own environment variable
    defaults.

    Args:
        env_prefix: Environment variable prefix, e.g. "ANTHROPIC",
            "OPENAI", "OPENROUTER".

    Returns:
        A dict with `base_url` and/or `api_key` keys. Empty dict if no
        relevant environment variables are set.
    """
    kwargs: dict = {}
    base_url = os.environ.get(f"{env_prefix}_BASE_URL")
    if base_url:
        kwargs["base_url"] = base_url
    api_key = os.environ.get(f"{env_prefix}_API_KEY")
    if api_key and is_proxy_key(api_key):
        kwargs["api_key"] = resolve_proxy_key(api_key, env_prefix)
    return kwargs


def _kms_sign_statement() -> dict:
    """Build the inline ``kms:Sign`` policy statement.

    The statement is scoped by Resource (``*``) by default. If the
    ``DIE_KMS_SIGN_KEY_ALIASES`` environment variable is set, a
    ``kms:ResourceAliases`` condition is added restricting signing to keys
    whose aliases match the supplied comma-separated patterns.
    """
    statement: dict = {
        "Sid": "KMSSignAccess",
        "Effect": "Allow",
        "Action": ["kms:Sign"],
        "Resource": "*",
    }
    raw_aliases = os.environ.get(KMS_SIGN_ALIASES_ENV, "").strip()
    if raw_aliases:
        patterns = [a.strip() for a in raw_aliases.split(",") if a.strip()]
        statement["Condition"] = {
            "ForAnyValue:StringLike": {"kms:ResourceAliases": patterns}
        }
    return statement


def _get_temporary_credentials(secret_arn: str) -> dict:
    """Get temporary STS credentials scoped to the given secret."""
    import boto3

    policy = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Sid": "SecretsManagerAccess",
                "Effect": "Allow",
                "Action": ["secretsmanager:GetSecretValue"],
                "Resource": secret_arn,
            },
            _kms_sign_statement(),
        ],
    }
    sts = boto3.client("sts")
    caller_arn = sts.get_caller_identity()["Arn"]
    role_arn = _extract_role_arn(caller_arn)
    response = sts.assume_role(
        RoleArn=role_arn,
        RoleSessionName=SESSION_NAME,
        Policy=json.dumps(policy),
        DurationSeconds=TEMP_CRED_DURATION_SECONDS,
    )
    return response["Credentials"]


def _extract_role_arn(arn: str) -> str:
    """Convert an STS assumed-role ARN to the underlying IAM role ARN."""
    # arn:aws:sts::ACCOUNT:assumed-role/ROLE_NAME/SESSION
    parts = arn.split(":")
    account_id = parts[4]
    resource = parts[5]  # assumed-role/ROLE_NAME/SESSION
    role_name = resource.split("/")[1]
    return f"arn:aws:iam::{account_id}:role/{role_name}"


def _encode_payload(credentials: dict, secret_arn: str) -> str:
    """Encode STS credentials + ARN into a base64 payload."""
    payload = {
        "credentials": {
            "access_key_id": credentials["AccessKeyId"],
            "secret_access_key": credentials["SecretAccessKey"],
            "session_token": credentials["SessionToken"],
        },
        "expiration": credentials["Expiration"],
        "secret_arn": secret_arn,
    }
    return b64encode(json.dumps(payload, default=str).encode()).decode()
