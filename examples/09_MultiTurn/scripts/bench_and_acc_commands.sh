mkdir -p logs/kimi_coding_v3_tooldelaystudy

bash examples/09_MultiTurn/scripts/run_full_benchmark.sh examples/09_MultiTurn/kimi_coding_v3.yaml http://localhost:8001 2>&1 | tee logs/kimi_coding_v3_tooldelaystudy/benchmark.log