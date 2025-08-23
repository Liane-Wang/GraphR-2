#!/bin/bash

# 定义变量
VIRTUOSO_HOME="virtuoso/virtuoso-opensource"
DATABASE_DIR="$VIRTUOSO_HOME/database"
VIRTUOSO_BIN="$VIRTUOSO_HOME/bin"
ISQL_PORT="1111"
ISQL_USER="dba"
ISQL_PASS="dba"
RDF_DIR="."  # 数据目录
GRAPH_NAME="http://freebase.com"

# 检查 Virtuoso 路径
if [ ! -d "$VIRTUOSO_HOME" ]; then
    echo "Error: Virtuoso directory $VIRTUOSO_HOME does not exist."
    exit 1
fi

# 检查数据库路径
if [ ! -d "$DATABASE_DIR" ]; then
    echo "Error: Database directory $DATABASE_DIR does not exist. Creating it..."
    mkdir -p "$DATABASE_DIR"
fi

# 启动 Virtuoso
echo "Starting Virtuoso server..."
# cd "$DATABASE_DIR"
"$VIRTUOSO_BIN/virtuoso-t" +wait &
sleep 5  # 等待 Virtuoso 启动
"$VIRTUOSO_BIN/isql" "$ISQL_PORT" "$ISQL_USER" "$ISQL_PASS" <<EOF
ld_dir('$RDF_DIR', 'FilterFreebase', '$GRAPH_NAME'); 
rdf_loader_run();
EOF

# 检查加载结果
if [ $? -eq 0 ]; then
    echo "RDF data loaded successfully into graph $GRAPH_NAME."
else
    echo "Error: Failed to load RDF data."
    exit 1
fi

# 检查加载列表
echo "Checking load list..."
"$VIRTUOSO_BIN/isql" "$ISQL_PORT" "$ISQL_USER" "$ISQL_PASS" <<EOF
SELECT * FROM DB.DBA.load_list;
EOF

# 检查三元组数量
echo "Checking the number of triples loaded..."
"$VIRTUOSO_BIN/isql" "$ISQL_PORT" "$ISQL_USER" "$ISQL_PASS" <<EOF
SPARQL SELECT COUNT(*) { ?s ?p ?o };
exit;
EOF

echo "Virtuoso operations completed. Verify the outputs for load status and triple count."
