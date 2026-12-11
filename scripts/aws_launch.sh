#!/usr/bin/env bash
# Launch one w3d GPU instance on AWS, bootstrap it, and arm the on-box watchdog that uploads results
# to S3 and powers the box off (instance-initiated shutdown = terminate) when the work is done.
#
#   scripts/aws_launch.sh <name> [g6e.xlarge|g6e.2xlarge] [git-ref]
#
# Runs as the scoped `w3d` profile (a scoped IAM role you set up yourself; not included here); the role can only launch these two
# types, only tagged Project=w3d, only in us-east-1, only into the tagged subnet/security group.
# Steps:
#   1. preflight: type allowed, no live instance with this name, quota not exceeded, bucket reachable
#   2. run-instances: latest Deep Learning OSS Nvidia Driver AMI (PyTorch 2.7, Ubuntu 22.04),
#      gp3 root of DISK_GB (default 300), IMDSv2 only, instance profile w3d-instance; tries each
#      subnet tagged Project=w3d in turn when a zone has no capacity for the type
#   3. scripts/pod_bootstrap.sh <name> <ip> <git-ref> (same recipe as the Prime pods; user ubuntu)
#   4. restores shared caches (episodes, labels) from s3://<bucket>/cache/ so they are not recomputed
#   5. starts scripts/aws_watchdog.sh on the box (see that file for the shutdown rules)
# Prints the orx commands to register the host and start a run.
set -euo pipefail
name=${1:?usage: aws_launch.sh <name> [type] [git-ref]}
type=${2:-g6e.xlarge}
ref=${3:-HEAD}
disk=${DISK_GB:-300}
export AWS_PROFILE=${AWS_PROFILE:-w3d} AWS_REGION=us-east-1
cd "$(dirname "$0")/.."

case $type in
  g6e.xlarge) vcpu=4 ;;
  g6e.2xlarge) vcpu=8 ;;
  *) echo "[launch] type $type is not allowed by the w3d role" >&2; exit 2 ;;
esac
[[ $name =~ ^[a-z0-9-]+$ ]] || { echo "[launch] name must be lowercase letters, digits, dashes" >&2; exit 2; }
(( disk <= 400 )) || { echo "[launch] DISK_GB must be <= 400 (role limit)" >&2; exit 2; }

# The box gets `git archive <ref>`: uncommitted edits to tracked files would silently not ship,
# and the results could not be tied to a commit. Refuse instead.
if [[ $ref == HEAD ]] && ! git diff --quiet HEAD -- . ':!docs'; then
  echo "[launch] tracked files have uncommitted changes; commit them first (the box runs the commit):" >&2
  git status --short --untracked-files=no -- . ':!docs' >&2; exit 2
fi
commit=$(git rev-parse "$ref")

acct=$(aws sts get-caller-identity --query Account --output text)
bucket=w3d-runs-$acct

echo "[launch] preflight"
live=$(aws ec2 describe-instances \
  --filters Name=tag:Project,Values=w3d Name=instance-state-name,Values=pending,running,stopping,stopped \
  --query 'Reservations[].Instances[].[InstanceId,InstanceType,Tags[?Key==`Name`]|[0].Value]' --output text)
if [[ -n $live ]] && awk -v n="$name" '$3==n {f=1} END {exit !f}' <<<"$live"; then
  echo "[launch] an instance named $name is already live:" >&2; echo "$live" >&2; exit 2
fi
used=0
while read -r _ t _; do
  case $t in g6e.xlarge) used=$((used + 4)) ;; g6e.2xlarge) used=$((used + 8)) ;; esac
done <<<"$live"
quota=$(aws service-quotas get-service-quota --service-code ec2 --quota-code L-DB2E81BA \
  --query 'Quota.Value' --output text | cut -d. -f1)
if (( used + vcpu > quota )); then
  echo "[launch] G/VT on-demand quota $quota vCPU, $used in use, $type needs $vcpu" >&2; exit 2
fi
aws s3 ls "s3://$bucket/" >/dev/null
[[ -n $live ]] && { echo "[launch] other w3d instances live:"; echo "$live"; }

ami=$(aws ssm get-parameter \
  --name /aws/service/deeplearning/ami/x86_64/oss-nvidia-driver-gpu-pytorch-2.7-ubuntu-22.04/latest/ami-id \
  --query Parameter.Value --output text)
# every subnet tagged Project=w3d is a candidate; g6e capacity comes and goes per zone, so try each
subnets=$(aws ec2 describe-subnets --filters Name=tag:Project,Values=w3d \
  --query 'Subnets[].[AvailabilityZone,SubnetId]' --output text | sort)
sg=$(aws ec2 describe-security-groups --filters Name=tag:Project,Values=w3d \
  --query 'SecurityGroups[0].GroupId' --output text)
tags="{Key=Project,Value=w3d},{Key=Name,Value=$name}"
# The rest of the launch runs over ssh: a box this laptop cannot reach never gets its watchdog and
# runs until terminated by hand. Princeton's NAT address changes, so check before paying for a box.
myip=$(curl -fsS https://checkip.amazonaws.com)
allowed=$(aws ec2 describe-security-groups --group-ids "$sg" \
  --query 'SecurityGroups[0].IpPermissions[?FromPort==`22`].IpRanges[].CidrIp' --output text)
if ! python3 -c 'import ipaddress, sys; ip = ipaddress.ip_address(sys.argv[1]); sys.exit(not any(ip in ipaddress.ip_network(c) for c in sys.argv[2:]))' "$myip" $allowed; then
  echo "[launch] this machine ($myip) is not allowed to ssh by $sg (allowed: $allowed)." >&2
  echo "[launch] add it with an admin profile (the w3d role cannot edit security groups):" >&2
  echo "  aws ec2 authorize-security-group-ingress --profile agent-toolkit --region us-east-1 --group-id $sg --protocol tcp --port 22 --cidr $myip/32" >&2
  exit 2
fi
err=$(mktemp)  # per-launch: parallel launches must not share one error file

id=""
while read -r az subnet; do
  echo "[launch] $type in $az, AMI $ami, ${disk} GB, subnet $subnet, sg $sg"
  if id=$(aws ec2 run-instances \
    --image-id "$ami" --instance-type "$type" --count 1 \
    --subnet-id "$subnet" --security-group-ids "$sg" --key-name w3d-key \
    --iam-instance-profile Name=w3d-instance \
    --instance-initiated-shutdown-behavior terminate \
    --metadata-options HttpTokens=required,HttpEndpoint=enabled \
    --block-device-mappings "[{\"DeviceName\":\"/dev/sda1\",\"Ebs\":{\"VolumeSize\":$disk,\"VolumeType\":\"gp3\",\"DeleteOnTermination\":true}}]" \
    --tag-specifications "ResourceType=instance,Tags=[$tags]" "ResourceType=volume,Tags=[$tags]" \
    --query 'Instances[0].InstanceId' --output text 2>"$err"); then
    break
  fi
  id=""
  if grep -q InsufficientInstanceCapacity "$err"; then
    echo "[launch] no $type capacity in $az; trying the next zone"
  else
    cat "$err" >&2; exit 1
  fi
done <<<"$subnets"
[[ -n $id ]] || { echo "[launch] no $type capacity in any tagged zone; retry later or tag more subnets" >&2; exit 1; }
echo "[launch] $id launched; to undo: scripts/aws_terminate.sh $id"
# Until the watchdog is armed nothing on the box will ever power it off: any failure from here on
# terminates it rather than leaving an unattended GPU running.
armed=0
cleanup() {
  if (( ! armed )); then
    echo "[launch] failed before the watchdog was armed; terminating $id" >&2
    aws ec2 terminate-instances --instance-ids "$id" --query 'TerminatingInstances[0].CurrentState.Name' --output text >&2
  fi
}
trap cleanup EXIT
aws ec2 wait instance-running --instance-ids "$id"
ip=$(aws ec2 describe-instances --instance-ids "$id" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
echo "[launch] $id running at $ip"

POD_USER=ubuntu W3D_WEIGHTS_S3="s3://$bucket/weights" scripts/pod_bootstrap.sh "$name" "$ip" "$ref"

echo "[launch] restoring shared caches from s3://$bucket/cache/ (if any)"
ssh "$name" "mkdir -p ~/w3d/cache && aws s3 sync s3://$bucket/cache/ ~/w3d/cache/ --only-show-errors" || \
  echo "[launch] cache restore failed; stages will recompute" >&2

echo "[launch] recording provenance"
ssh "$name" "cat > ~/provenance.json" <<JSON
{"name": "$name", "instance_id": "$id", "instance_type": "$type", "ami": "$ami", "disk_gb": $disk,
 "git_ref": "$ref", "git_commit": "$commit", "launched_utc": "$(date -u +%FT%TZ)",
 "gpu": "$(ssh "$name" 'nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader' | tr -d '"')"}
JSON

echo "[launch] arming watchdog"
# copied from the working tree, not the git-ref tree, so a fix to it never waits on a commit
scp -q scripts/aws_watchdog.sh "$name:aws_watchdog.sh"
# GRACE_MIN: minutes the box waits after the last run before powering off (watchdog default 20).
# A driver on a laptop that may sleep should raise it, or the box dies between queued runs.
ssh "$name" "nohup env GRACE_MIN=${GRACE_MIN:-20} bash aws_watchdog.sh $name $bucket > /dev/null 2>&1 &"
ssh "$name" "sleep 2; pgrep -f aws_watchdog.sh >/dev/null && tail -2 ~/watchdog.log"
armed=1

cat <<MSG
[launch] done. $name = $id ($ip). Watchdog log on the box: ~/watchdog.log
  wait for 'setup complete':   ssh $name 'tail -1 ~/setup.log'
  register with orx:           script -q /dev/null orx compute connect ssh --host $name < /dev/null
                               orx compute test ssh --host $name --no-container
  start a run:                 orx exp run <node-id> --backend ssh --host $name --no-container
  terminate by hand:           scripts/aws_terminate.sh $name
MSG
