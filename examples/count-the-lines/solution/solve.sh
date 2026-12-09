#!/bin/bash
wc -l < /app/work/words.txt | tr -d ' ' > /app/work/count.txt
