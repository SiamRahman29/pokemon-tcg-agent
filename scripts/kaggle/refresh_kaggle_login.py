"""Renew the Kaggle CLI's OAuth access token before it expires.

The CLI (kagglesdk 2.2.4, KaggleCredentials.access_token_has_expired) renews
the 12-hour token only 30 minutes AFTER it has expired, so every 12 hours all
Kaggle calls fail for half an hour and the PPO chain loses a learner. Run
hourly (scripts/systemd/kaggle-login-refresh.timer) with the CLI's own Python:
when the token has under 2 hours left, renew it through the stored refresh
token. The token is never printed.

    ~/.local/share/uv/tools/kaggle/bin/python scripts/kaggle/refresh_kaggle_login.py
"""
from datetime import datetime, timedelta, timezone

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk import KaggleCredentials


def main() -> int:
    with KaggleApi().build_kaggle_client() as client:
        creds = KaggleCredentials.load(client=client)
        if creds is None:
            print("no OAuth login stored (~/.kaggle/credentials.json): nothing to renew")
            return 0
        exp = creds._access_token_expiration
        now = datetime.now(timezone.utc)
        if exp is not None and exp - now > timedelta(hours=2):
            print(f"{now:%m-%d %H:%M}Z token valid until {exp:%m-%d %H:%M}Z")
            return 0
        creds.refresh_access_token()
        print(f"{now:%m-%d %H:%M}Z renewed; valid until {creds._access_token_expiration:%m-%d %H:%M}Z")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
