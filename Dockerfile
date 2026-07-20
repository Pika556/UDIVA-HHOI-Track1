FROM python:3.11-slim
WORKDIR /app
COPY . /app
# The submitted pipeline is stdlib-only; nothing to install.
CMD ["python", "--version"]
