#!/usr/bin/env bash
# Boot a local kind cluster, install the chart, wait for rollout, capture state.
set -euo pipefail

CLUSTER_NAME="${CLUSTER_NAME:-posttrain-forge}"
NAMESPACE="${NAMESPACE:-posttrain-forge}"
CHART="${CHART:-infra/helm/posttrain-forge}"
RELEASE="${RELEASE:-posttrain-forge}"

echo "==> creating kind cluster ${CLUSTER_NAME}"
kind create cluster --name "${CLUSTER_NAME}" --wait 120s || true
kubectl create namespace "${NAMESPACE}" --dry-run=client -o yaml | kubectl apply -f -

echo "==> installing/upgrading Helm release ${RELEASE}"
helm upgrade --install "${RELEASE}" "${CHART}" \
  --namespace "${NAMESPACE}" \
  --set image.repository=posttrain-forge \
  --set image.tag=local \
  --wait --timeout 5m

echo "==> rollout status"
kubectl rollout status "deployment/${RELEASE}" --namespace "${NAMESPACE}" --timeout=300s

echo "==> pods, services, hpa, cronjobs"
kubectl get pods,svc,hpa,cronjobs --namespace "${NAMESPACE}"

echo "==> done: demo at http://localhost:30080/demo (port-forward below)"
kubectl port-forward --namespace "${NAMESPACE}" "svc/${RELEASE}" 8080:80 >/dev/null 2>&1 &
echo "    kubectl port-forward -n ${NAMESPACE} svc/${RELEASE} 8080:80"
