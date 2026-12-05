#!/usr/bin/env bash
# LyricSync - synced .lrc lyrics from any song, on your own GPU
# Copyright (C) 2026 Enzo Quirici
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.
# LyricSync launcher: sets itself up on first run, then just starts the app.
set -e
cd "$(dirname "$(readlink -f "$0")")"

ENV=.venv
STAMP="$ENV/.req-hash"
if command -v sha256sum >/dev/null; then
    HASH=$(sha256sum requirements.txt | cut -d' ' -f1)
else  # macOS
    HASH=$(shasum -a 256 requirements.txt | cut -d' ' -f1)
fi

# First run (or requirements.txt changed): build the private Python environment
if [ ! -x "$ENV/bin/python" ] || [ "$(cat "$STAMP" 2>/dev/null)" != "$HASH" ]; then
    echo ">> Setting up LyricSync (first run only, this downloads a few GB)..."
    if command -v uv >/dev/null; then
        [ -x "$ENV/bin/python" ] || uv venv -q -p 3.12 "$ENV"
        VIRTUAL_ENV="$ENV" uv pip install -r requirements.txt --index-strategy unsafe-best-match
    else
        [ -x "$ENV/bin/python" ] || python3.12 -m venv "$ENV"
        "$ENV/bin/pip" install -r requirements.txt
    fi
    echo "$HASH" > "$STAMP"
fi

# Let faster-whisper find the CUDA/cuDNN libs that came with torch (Linux only)
if [ "$(uname)" = "Linux" ]; then
    NV=$("$ENV/bin/python" -c "import nvidia, os; print(os.path.dirname(nvidia.__path__[0]))" 2>/dev/null)/nvidia
    for d in "$NV"/*/lib; do [ -d "$d" ] && LD_LIBRARY_PATH="$d${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"; done
    export LD_LIBRARY_PATH
fi

exec "$ENV/bin/python" app.py "$@"
