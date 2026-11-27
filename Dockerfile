FROM python:3.12-alpine
RUN apk add --no-cache tzdata
WORKDIR /app
COPY app/ /app/
ENV WORK_DIR=/work DOWNLOAD_DIR=/downloads PORT=8080 PYTHONUNBUFFERED=1 TZ=Asia/Tokyo
EXPOSE 8080
VOLUME ["/work", "/downloads"]
CMD ["python", "app.py"]
