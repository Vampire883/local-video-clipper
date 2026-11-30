#!/bin/sh
# Local Video Clipper — set up the `local-video-clipper` command. Usage: sh install.sh
# Requires: Python 3.10+ and FFmpeg on PATH. See requirements.txt for optional extras.
set -e
DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$DIR"
echo "Checking Python...";  python3 --version
echo "Checking FFmpeg...";  ffmpeg -version | head -n 1
[ -f dashboard.html ] || { echo "dashboard.html missing — download the full repository."; exit 1; }
python3 -m py_compile local_video_clipper.py
chmod +x local_video_clipper.py
mkdir -p "$HOME/.local/bin"
cat > "$HOME/.local/bin/local-video-clipper" <<WRAP
#!/bin/sh
exec python3 "$DIR/local_video_clipper.py" "\$@"
WRAP
chmod +x "$HOME/.local/bin/local-video-clipper"
echo ""
echo "Installed from: $DIR"
echo "  Dashboard:  local-video-clipper   (or: python3 $DIR/local_video_clipper.py)"
echo "  CLI:        local-video-clipper video.mp4 --num-clips 5"
echo "  Self-test:  python3 $DIR/tests.py"
echo "(Make sure ~/.local/bin is on your PATH.)"
