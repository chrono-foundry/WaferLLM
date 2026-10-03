# Decode

## Overview

This folder contains the implementation of the **Decode** algorithm for transformer model inference on Cerebras WSE-3.

## Platform

- **Cerebras SDK version**: 2.10
- **Cerebras ML Software version**: 2.5
- **Hardware**: WSE-3 only

## Configuration

The Decode implementation uses JSON configuration files to specify model parameters. Example configuration files can be found in `model_config/`.

**Configuration Parameters:**
- `Pw`: Number of PE columns
- `Ph`: Number of PE rows
- `pe_num_p_h_group`: Number of PEs per horizontal communication group
- `pe_num_p_v_group`: Number of PEs per vertical communication group
- `pe_num_p_group_in_head`: Number of PEs per group within an attention head
- `bsz`: Batch size
- `dim`: Model hidden dimension
- `n_heads`: Number of attention heads
- `n_kv_heads`: Number of key-value heads (for grouped-query attention)
- `head_dim`: Dimension per attention head
- `seq_len`: Maximum sequence length
- `ffn_dim`: Feed-forward network hidden dimension

Optional per-PE tile sizes are:

- `h_dim_p_pe`
- `v_dim_p_pe`
- `seq_len_p_pe`
- `ffn_dim_p_pe`

When omitted, these values are computed using ceiling division.

## Run with Simulator

The simulator allows you to test and debug your Decode implementation before deploying to actual hardware.

```bash
# bash ./run_sim.sh [config_file]
# If no config file is specified, uses config.json or default values
# Example with test configuration
bash ./run_sim.sh test_config/small_00.json
```

The optional second argument enables simulator debugging:

```bash
bash ./run_sim.sh test_config/small_00.json true
```
Alternatively, the no-appliance runner can execute the simulator and write the result to CSV:

```bash
# run_wse3_noappliance.sh CONFIG SIMULATOR CSV_OUTPUT
bash ./run_wse3_noappliance.sh test_config/small_00.json true output.csv
```

**Note:** The simulator provides cycle-accurate performance estimates and allows debugging without consuming actual hardware resources.

## Run with Cerebras

Deploy and execute your Decode algorithm on the actual WSE-3 hardware.

```bash
# bash ./run_wse3.sh [config_file] [true for simulator | false for real device]
# If no config file is specified, uses config.json or default values
# Example with test configuration
bash ./run_wse3.sh model_config/llama8B_4k_1_240.json false # Running on real WSE-3
```

## Run CSV sweeps

`run_csv_sweep.sh` generates one JSON configuration per CSV row, compiles it, runs it, and appends the measured result to a timestamped result CSV.

Run the complete simulator sweep:

```bash
CSV_INPUT=valid_config/sweep_all.csv \
SIMULATOR=true \
bash ./run_csv_sweep.sh
```

If `CSV_INPUT` is omitted, the default is `valid_config/sweep_hardware_all.csv`.
This file includes cases that are too large for practical simulation, so use `sweep_all.csv` for simulator sweeps.

Generated configurations and logs are written under timestamped `config_sweep_*` and `log_sweep_*` directories. Measurements are appended to `results_sweep_*.csv`.


## Prerequisites
- Verify your environment is properly configured with Cerebras SDK
    - Either Cerebras SDK Appliance or Cerebras SDK Client is compatible.
- Check that you have the necessary permissions to run on hardware
- `jq` is required as well.
- Ensure you have access to a WSE-3 system if you try with hardware.
