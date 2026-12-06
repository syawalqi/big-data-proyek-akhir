#!/usr/bin/env bash
# Source before manual Spark inspection; full runs use the bounded runner.
WEEK9_DATA_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export JAVA_HOME=/home/galih/.local/share/mise/installs/java/11.0.32+9
export HADOOP_HOME=/home/galih/opt/hadoop-3.4.1
WEEK9_RUNTIME_ROOT=/home/galih/.cache/bigdata-week9-data
export PYSPARK_PYTHON="$WEEK9_RUNTIME_ROOT/.venv-spark/bin/python"
export PYSPARK_DRIVER_PYTHON="$PYSPARK_PYTHON"
export SPARK_HOME="$WEEK9_RUNTIME_ROOT/.venv-spark/lib/python3.11/site-packages/pyspark"
export PATH="$JAVA_HOME/bin:$HADOOP_HOME/bin:$PATH"
