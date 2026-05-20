#!/bin/bash
# Poll download progress every 60s
while true; do
  D=$(D:/ProgramData/anaconda3/envs/gemmapreview/python.exe "J:/amr/neuron_transplant/scripts/ssh_run.py" "du -sh /root/autodl-tmp/gemma-4-31B-it/ 2>&1 | awk '{print \$1}' && tail -1 /root/autodl-tmp/download.log 2>&1 | grep -oE '[0-9]+(\.[0-9]+)?[GM]B?/[0-9]+(\.[0-9]+)?[GM]B?|[0-9]+(\.[0-9]+)?MB/s|\[A' | head -3 | tr '\n' ' '" 2>/dev/null | tail -2 | tr '\n' ' ')
  echo "$(date +%H:%M:%S) | $D"
  # Check if done
  if D:/ProgramData/anaconda3/envs/gemmapreview/python.exe "J:/amr/neuron_transplant/scripts/ssh_run.py" "ps -p 1975 > /dev/null && echo running || echo done" 2>&1 | grep -q done; then
    echo "DOWNLOAD COMPLETED OR PROCESS DIED"
    D:/ProgramData/anaconda3/envs/gemmapreview/python.exe "J:/amr/neuron_transplant/scripts/ssh_run.py" "tail -10 /root/autodl-tmp/download.log && echo === && du -sh /root/autodl-tmp/gemma-4-31B-it/ && ls -la /root/autodl-tmp/gemma-4-31B-it/*.safetensors"
    break
  fi
  sleep 60
done
