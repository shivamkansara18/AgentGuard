#!/bin/sh
set -eu

token=${AGENTGUARD_API_TOKEN:-}
case "$token" in
    *[!0-9a-fA-F]*) token= ;;
esac
if [ "${#token}" -ne 64 ]; then
    echo 'AGENTGUARD_API_TOKEN must be 64 hexadecimal characters' >&2
    exit 1
fi
