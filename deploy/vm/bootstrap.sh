#!/usr/bin/env bash
set -euo pipefail

APP_DIR="/opt/insurance-actuarial-pricing"
sudo mkdir -p "$APP_DIR/data"
sudo rsync -a --exclude='.git' ./ "$APP_DIR/"
python3 -m venv "$APP_DIR/venv"
"$APP_DIR/venv/bin/pip" install --no-cache-dir -r "$APP_DIR/requirements.txt"

if [ ! -f "$APP_DIR/.env" ]; then
  cp "$APP_DIR/.env.example" "$APP_DIR/.env"
  echo "Populate INSURANCE_API_KEY and SESSION_SECRET in $APP_DIR/.env before starting."
fi

cat <<'EOF' | sudo tee /etc/systemd/system/insurance-pricing.service >/dev/null
[Unit]
Description=Insurance Actuarial Pricing Engine v1.0.0 Service
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/insurance-actuarial-pricing
EnvironmentFile=/opt/insurance-actuarial-pricing/.env
ExecStart=/opt/insurance-actuarial-pricing/venv/bin/python main.py serve
Restart=on-failure

[Install]
WantedBy=multi-user.target
EOF

sudo systemctl daemon-reload
sudo systemctl enable --now insurance-pricing
