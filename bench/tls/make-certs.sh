#!/bin/sh
# SPDX-License-Identifier: GPL-2.0-only
#
# The certificates of the HTTPS gate (issue 19), made with the key and the
# authority of the run itself, so the pipeline needs nothing from outside.
#
#   ca.pem                  the authority; the agent trusts this file only
#   server.pem, server.key  a certificate for 10.0.2.2 (the host as the guest sees
#                           it), 127.0.0.1 and localhost, valid now
#   wrong.pem, wrong.key    a certificate from the same authority for another name
#   expired.pem, expired.key  one for the right addresses that ended yesterday
#
# Usage: make-certs.sh DIRECTORY
set -eu
dir=$1
mkdir -p "$dir"
cd "$dir"

openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes \
  -keyout ca.key -out ca.pem -days 30 -subj "/CN=Rabbit gate authority" \
  -addext "basicConstraints=critical,CA:TRUE" -addext "keyUsage=critical,keyCertSign,cRLSign" \
  2>/dev/null

stamp() { # days-from-now (negative: past)
  date -u -d "$1 days" +%Y%m%d%H%M%SZ 2>/dev/null || {
    case $1 in -*) offset=$1 ;; *) offset=+$1 ;; esac
    date -u -v"${offset}d" +%Y%m%d%H%M%SZ
  }
}
mkdir -p ca-db && : > ca-db/index.txt && echo 01 > ca-db/serial
cat > ca.cnf <<CONF
[ ca ]
default_ca = rabbit
[ rabbit ]
dir = ./ca-db
database = ./ca-db/index.txt
new_certs_dir = ./ca-db
serial = ./ca-db/serial
default_md = sha256
policy = anything
unique_subject = no
[ anything ]
commonName = supplied
CONF

issue() { # name subjectAltName first-day last-day (days from now)
  openssl req -newkey ec -pkeyopt ec_paramgen_curve:prime256v1 -nodes \
    -keyout "$1.key" -out "$1.csr" -subj "/CN=$1" 2>/dev/null
  printf 'subjectAltName=%s\nbasicConstraints=CA:FALSE\nkeyUsage=digitalSignature\nextendedKeyUsage=serverAuth\n' "$2" > "$1.ext"
  openssl ca -batch -config ca.cnf -cert ca.pem -keyfile ca.key -in "$1.csr" -out "$1.pem" \
    -startdate "$(stamp "$3")" -enddate "$(stamp "$4")" -extfile "$1.ext" -notext 2>/dev/null
}

# The certificates begin a day in the past, so a guest whose clock is a little
# behind the one that made them still finds them valid.
issue server "IP:10.0.2.2,IP:127.0.0.1,DNS:localhost" -1 30
issue wrong "DNS:other.example,IP:192.0.2.1" -1 30
# One that has ended: it began three days ago and ended yesterday.
issue expired "IP:10.0.2.2,IP:127.0.0.1,DNS:localhost" -3 -1
echo "certificates in $dir"
