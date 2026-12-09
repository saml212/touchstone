FROM python:3.12-slim
WORKDIR /srv
COPY server.py /srv/server.py
RUN mkdir -p /var/lib/store && python3 /srv/server.py --init
EXPOSE 8000
CMD ["python3", "/srv/server.py"]
