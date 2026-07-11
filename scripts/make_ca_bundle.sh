#!/usr/bin/env bash
# Build a CA bundle that includes the macOS keychain roots (including any
# TLS-intercepting proxy CA) on top of certifi's bundle. Only needed for Hugging
# Face network access behind such a proxy. Offline runs (SLM_OFFLINE=1) against
# the local cache do not need this.
#
# Output: mac-ca-bundle.pem  (auto-detected by slm_common.setup_hf_env)
set -euo pipefail
cd "$(dirname "$0")/.."

BUNDLE=mac-ca-bundle.pem
uv run python -c "import certifi, shutil; shutil.copy(certifi.where(), '$BUNDLE')"

for kc in \
  /System/Library/Keychains/SystemRootCertificates.keychain \
  /Library/Keychains/System.keychain \
  "$HOME/Library/Keychains/login.keychain-db"; do
  if [[ -e "$kc" ]]; then
    security find-certificate -a -p "$kc" >> "$BUNDLE" 2>/dev/null && echo "added $kc"
  fi
done

echo "Wrote $BUNDLE"
