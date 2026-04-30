#!/bin/bash
set -euo pipefail

exec > >(tee /var/log/runner-setup.log) 2>&1

RUNNER_VERSION="${runner_version}"
GITHUB_OWNER="${github_owner}"
GITHUB_REPO="${github_repo}"

dnf install -y docker git gcc gcc-c++ libicu openssl-devel
systemctl enable docker
systemctl start docker

DOCKER_COMPOSE_VERSION="v2.36.0"
mkdir -p /usr/local/lib/docker/cli-plugins
curl -fsSL "https://github.com/docker/compose/releases/download/$${DOCKER_COMPOSE_VERSION}/docker-compose-linux-x86_64" \
  -o /usr/local/lib/docker/cli-plugins/docker-compose
chmod +x /usr/local/lib/docker/cli-plugins/docker-compose

curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | HOME=/home/ec2-user su -s /bin/bash ec2-user -c 'sh -s -- -y'

RUNNER_DIR=/home/ec2-user/actions-runner
mkdir -p "$RUNNER_DIR"
cd "$RUNNER_DIR"

curl -fsSL "https://github.com/actions/runner/releases/download/v$${RUNNER_VERSION}/actions-runner-linux-x64-$${RUNNER_VERSION}.tar.gz" -o runner.tar.gz
tar xzf runner.tar.gz
rm runner.tar.gz

usermod -aG docker ec2-user

chown -R ec2-user:ec2-user "$RUNNER_DIR"

INSTANCE_ID=$(ec2-metadata -i | cut -d' ' -f2)

GH_TOKEN=$(aws ssm get-parameter --name /turnstile/github-runner-pat --with-decryption --region us-east-1 --query 'Parameter.Value' --output text)
REG_TOKEN=$(curl -fsSL \
  -X POST \
  -H "Authorization: token $GH_TOKEN" \
  -H "Accept: application/vnd.github+json" \
  "https://api.github.com/repos/$GITHUB_OWNER/$GITHUB_REPO/actions/runners/registration-token" \
  | python3 -c "import sys,json; print(json.load(sys.stdin)['token'])")

su -c "cd $RUNNER_DIR && ./config.sh --url https://github.com/$GITHUB_OWNER/$GITHUB_REPO --token $REG_TOKEN --name turnstile-$${INSTANCE_ID} --labels self-hosted,linux --unattended --replace" ec2-user

cd "$RUNNER_DIR"
./svc.sh install ec2-user
./svc.sh start
