# Get CSV file from command line argument (default: valid_config/sweep_hardware_all.csv)
CSV_INPUT=${CSV_INPUT:-valid_config/sweep_hardware_all.csv}

# Check if CSV file exists
if [ ! -f "$CSV_INPUT" ]; then
    echo "Error: CSV file not found: $CSV_INPUT"
    exit 1
fi

# Get simulator flag (default: false)
SIMULATOR=${SIMULATOR:-false}

echo "Using CSV file: $CSV_INPUT"
echo "Simulator mode: $SIMULATOR"

# Get the timestamp
TIMESTAMP=$(date +"%Y%m%d%H%M")
RESULTS_CSV="results_sweep_${TIMESTAMP}.csv"
LOG_DIR="log_sweep_${TIMESTAMP}"
CONFIG_DIR="config_sweep_${TIMESTAMP}"

echo "Timestamp: ${TIMESTAMP}"
echo "Results CSV file: ${RESULTS_CSV}"
echo "Log directory: ${LOG_DIR}"
echo "Config directory: ${CONFIG_DIR}"

mkdir -p ${LOG_DIR}
mkdir -p ${CONFIG_DIR}

MAIN_LOG="${LOG_DIR}/sweep.log"

echo "[$(date +%H:%M:%S)] Starting CSV sweep execution" | tee ${MAIN_LOG}
echo "[$(date +%H:%M:%S)] CSV file: ${CSV_INPUT}" | tee -a ${MAIN_LOG}

TASK_COUNT=0
SUCCESS_COUNT=0
FAILED_COUNT=0

# read csv
{
    read header
    
    while IFS=, read -r Pw Ph pe_num_p_h_group pe_num_p_v_group pe_num_p_group_in_head bsz dim n_heads n_kv_heads head_dim seq_len ffn_dim layer_num h_dim_p_pe v_dim_p_pe seq_len_p_pe ffn_dim_p_pe; do
        # skip empties
        [[ -z "$Pw" ]] && continue
        
        TASK_COUNT=$((TASK_COUNT + 1))
        CONFIG_FILE="${CONFIG_DIR}/config_task${TASK_COUNT}.json"
        
        echo "" | tee -a ${MAIN_LOG}
        echo "[$(date +%H:%M:%S)] [Task ${TASK_COUNT}] Processing configuration:" | tee -a ${MAIN_LOG}
        echo "  Pw=$Pw, Ph=$Ph, bsz=$bsz, dim=$dim, n_heads=$n_heads, head_dim=$head_dim" | tee -a ${MAIN_LOG}
        echo "  pe_num_p_h_group=$pe_num_p_h_group, pe_num_p_v_group=$pe_num_p_v_group, pe_num_p_group_in_head=$pe_num_p_group_in_head" | tee -a ${MAIN_LOG}
        echo "  h_dim_p_pe=$h_dim_p_pe, v_dim_p_pe=$v_dim_p_pe, seq_len_p_pe=$seq_len_p_pe, ffn_dim_p_pe=$ffn_dim_p_pe" | tee -a ${MAIN_LOG}
        echo "  Config file: ${CONFIG_FILE}" | tee -a ${MAIN_LOG}
        
        # generate json
        cat > ${CONFIG_FILE} << EOF
{
  "Pw": ${Pw},
  "Ph": ${Ph},
  "pe_num_p_h_group": ${pe_num_p_h_group},
  "pe_num_p_v_group": ${pe_num_p_v_group},
  "pe_num_p_group_in_head": ${pe_num_p_group_in_head},
  "bsz": ${bsz},
  "dim": ${dim},
  "n_heads": ${n_heads},
  "n_kv_heads": ${n_kv_heads},
  "head_dim": ${head_dim},
  "seq_len": ${seq_len},
  "ffn_dim": ${ffn_dim},
  "layer_num": ${layer_num},
  "h_dim_p_pe": ${h_dim_p_pe},
  "v_dim_p_pe": ${v_dim_p_pe},
  "seq_len_p_pe": ${seq_len_p_pe},
  "ffn_dim_p_pe": ${ffn_dim_p_pe}
}
EOF
        
        if [ $? -ne 0 ]; then
            echo "[$(date +%H:%M:%S)] [Task ${TASK_COUNT}] Failed to create config file" | tee -a ${MAIN_LOG}
            FAILED_COUNT=$((FAILED_COUNT + 1))
            continue
        fi
        
        # run_wse3_noappliance.shを実行
        echo "[$(date +%H:%M:%S)] [Task ${TASK_COUNT}] Executing run_wse3_noappliance.sh" | tee -a ${MAIN_LOG}
        
        if [ "$SIMULATOR" = "true" ]; then
            ./run_wse3_noappliance.sh ${CONFIG_FILE} true ${RESULTS_CSV} >> ${MAIN_LOG} 2>&1
        else
            ./run_wse3_noappliance.sh ${CONFIG_FILE} false ${RESULTS_CSV} >> ${MAIN_LOG} 2>&1
        fi
        
        EXIT_CODE=$?
        
        if [ $EXIT_CODE -eq 0 ]; then
            echo "[$(date +%H:%M:%S)] [Task ${TASK_COUNT}] Completed successfully" | tee -a ${MAIN_LOG}
            SUCCESS_COUNT=$((SUCCESS_COUNT + 1))
        else
            echo "[$(date +%H:%M:%S)] [Task ${TASK_COUNT}] Failed with exit code $EXIT_CODE" | tee -a ${MAIN_LOG}
            FAILED_COUNT=$((FAILED_COUNT + 1))
        fi
        
        # cleanup
        rm -rf out simfab_traces wio_flows_tmpdir.* 2>/dev/null
        
    done
} < "$CSV_INPUT"

echo "" | tee -a ${MAIN_LOG}
echo "[$(date +%H:%M:%S)] All simulations completed" | tee -a ${MAIN_LOG}
echo "Total tasks: ${TASK_COUNT}" | tee -a ${MAIN_LOG}
echo "Successful: ${SUCCESS_COUNT}" | tee -a ${MAIN_LOG}
echo "Failed: ${FAILED_COUNT}" | tee -a ${MAIN_LOG}
echo "" | tee -a ${MAIN_LOG}
echo "Configurations are in: ${CONFIG_DIR}/" | tee -a ${MAIN_LOG}
echo "CSV results are in: ${RESULTS_CSV}" | tee -a ${MAIN_LOG}
echo "Log is in: ${MAIN_LOG}" | tee -a ${MAIN_LOG}

echo "" | tee -a ${MAIN_LOG}
echo "=== Summary ===" | tee -a ${MAIN_LOG}
echo "Success: ${SUCCESS_COUNT}" | tee -a ${MAIN_LOG}
echo "Failed: ${FAILED_COUNT}" | tee -a ${MAIN_LOG}
