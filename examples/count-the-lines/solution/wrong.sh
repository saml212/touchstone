#!/bin/bash
# Counts words, not entries.
wc -w < /app/work/words.txt | tr -d ' ' > /app/work/count.txt
exit 0
