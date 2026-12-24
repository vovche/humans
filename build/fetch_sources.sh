#!/bin/sh
# Source data at the exact versions the models were made from.
set -e
SRC="${SRC:-$(cd "$(dirname "$0")/.." && pwd)/.src}"
mkdir -p "$SRC"
get() {
  [ -d "$SRC/$2" ] || git clone --filter=blob:none --no-checkout "$1" "$SRC/$2"
  git -C "$SRC/$2" checkout --quiet "$3"
}
get https://github.com/makehumancommunity/makehuman makehuman a8bc2d54ff0ac92e78ff71431b1023eda42bf482
get https://github.com/una-dinosauria/cmu-mocap cmu-mocap 09a07f54f3bbb58797325f009282d0b2048a2871
