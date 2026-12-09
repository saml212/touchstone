#!/bin/bash
n=0
while IFS= read -r _; do n=$((n + 1)); done < /app/work/words.txt
echo "$n" > /app/work/count.txt
