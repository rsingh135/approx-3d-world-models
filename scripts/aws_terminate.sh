#!/usr/bin/env bash
# List or terminate w3d instances (the role can only touch instances tagged Project=w3d).
#
#   scripts/aws_terminate.sh              # list live w3d instances
#   scripts/aws_terminate.sh <name|i-id>  # terminate it (root volume is deleted with it)
#
# The on-box watchdog normally powers boxes off itself after uploading to S3; use this when a box
# must go now. Check s3://w3d-runs-<account>/runs/<name>/ first if its results matter.
set -euo pipefail
export AWS_PROFILE=${AWS_PROFILE:-w3d} AWS_REGION=us-east-1
filters=(Name=tag:Project,Values=w3d Name=instance-state-name,Values=pending,running,stopping,stopped)

if [[ $# -eq 0 ]]; then
  aws ec2 describe-instances --filters "${filters[@]}" \
    --query 'Reservations[].Instances[].[Tags[?Key==`Name`]|[0].Value,InstanceId,InstanceType,State.Name,PublicIpAddress,LaunchTime]' \
    --output table
  exit 0
fi

target=$1
if [[ $target == i-* ]]; then
  ids=$target
else
  ids=$(aws ec2 describe-instances --filters "${filters[@]}" "Name=tag:Name,Values=$target" \
    --query 'Reservations[].Instances[].InstanceId' --output text)
fi
[[ -n $ids ]] || { echo "[terminate] no live w3d instance matches $target" >&2; exit 1; }
echo "[terminate] $target -> $ids"
aws ec2 terminate-instances --instance-ids $ids \
  --query 'TerminatingInstances[].[InstanceId,CurrentState.Name]' --output text
