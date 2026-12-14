#!/usr/bin/env bash
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/spark-env.sh"
export HADOOP_PID_DIR="$WEEK9_RUNTIME_ROOT/scripts/week9_logs/${WEEK9_RUN_ID:-run-20261108-c}/pids"
export HADOOP_LOG_DIR="$WEEK9_RUNTIME_ROOT/scripts/week9_logs/${WEEK9_RUN_ID:-run-20261108-c}/hadoop"
export HADOOP_HEAPSIZE_MAX=512
export HDFS_NAMENODE_OPTS='-Xmx512m -Xms256m'
export HDFS_DATANODE_OPTS='-Xmx512m -Xms256m'
case "${1:-status}" in
 status) "$JAVA_HOME/bin/jps" -l ;;
 start) echo 'Use the bounded run_week9.py orchestrator to start and track task-owned services.' >&2; exit 2 ;;
 stop)
  for role in datanode namenode; do
   if [[ -f "$HADOOP_PID_DIR/hadoop-$USER-$role.pid" ]]; then
    "$HADOOP_HOME/bin/hdfs" --daemon stop "$role"
   fi
  done ;;
 *) echo 'Usage: hdfs_only.sh status|stop (start is handled by bounded runner)' >&2; exit 2 ;;
esac
