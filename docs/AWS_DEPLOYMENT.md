# AWS EC2 & S3 Deployment Notes (Prototype Demonstration)

> **Security & Cost Notice:** This guide is for a **short-lived prototype demonstration** using 100% synthetic data. Never store access keys in Git, restrict Security Group ingress to your IP, and **terminate/delete AWS resources immediately after the demo**.

## 1. Reference Architecture

- **Amazon S3 (Artifact Store):** Private bucket storing approved model artifacts (`artifacts/models/`), evaluation reports (`artifacts/reports/`), and Tableau CSV exports (`data/tableau/`). Block all public access and enable default SSE-S3 encryption.
- **Amazon EC2 (Demo Host):** Single `t3.medium` (Ubuntu 22.04/24.04 LTS, 20 GB gp3 volume) running Docker Compose (`api` on port `8000` and `ui` on port `7860`).
- **IAM Role (Least Privilege):** Attach an EC2 instance profile with read-only access to the specific artifact prefix — no static `AWS_ACCESS_KEY_ID` / `AWS_SECRET_ACCESS_KEY` files on disk.

```json
{
  "Version": "2012-10-17",
  "Statement": [
    {
      "Effect": "Allow",
      "Action": ["s3:GetObject", "s3:ListBucket"],
      "Resource": [
        "arn:aws:s3:::<your-prototype-bucket>",
        "arn:aws:s3:::<your-prototype-bucket>/approved-artifacts/*"
      ]
    }
  ]
}
```

## 2. Security Group Rules (Restricted Access)

| Type | Protocol | Port | Source | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| SSH | TCP | `22` | `<YOUR_IP>/32` | Admin maintenance (or prefer AWS Systems Manager Session Manager) |
| Custom TCP | TCP | `8000` | `<YOUR_IP>/32` | FastAPI demo endpoints (`/health`, `/docs`) |
| Custom TCP | TCP | `7860` | `<YOUR_IP>/32` | Gradio analyst UI demo |

*Never open ports `22`, `8000`, or `7860` to `0.0.0.0/0` in shared or cloud environments.*

## 3. Deployment Steps

```bash
# 1. Locally upload approved synthetic artifacts to private S3 bucket
aws s3 sync artifacts/models/  s3://<your-prototype-bucket>/approved-artifacts/models/
aws s3 sync artifacts/reports/ s3://<your-prototype-bucket>/approved-artifacts/reports/
aws s3 sync data/tableau/      s3://<your-prototype-bucket>/approved-artifacts/tableau/

# 2. On EC2 instance (with Docker installed & IAM role attached)
git clone <your-repo-url>
cd banking-risk-copilot
aws s3 sync s3://<your-prototype-bucket>/approved-artifacts/models/  artifacts/models/
aws s3 sync s3://<your-prototype-bucket>/approved-artifacts/reports/ artifacts/reports/

# 3. Generate SQLite DB & launch services
docker compose up --build -d
curl -f http://127.0.0.1:8000/health
```

## 4. Verification Checklist

- [ ] `GET /health` returns `"status": "ready"` and `"synthetic_data_only": true`.
- [ ] `POST /predict/fraud`, `POST /predict/credit`, and `POST /ask` validate inputs and return `422` on malformed payloads.
- [ ] Gradio UI loads cleanly on port `7860` restricted to demo IP.
- [ ] No secrets, `.env` files, or raw credentials committed to Git.

## 5. Mandatory Post-Demo Teardown

```bash
docker compose down --volumes --remove-orphans
# In AWS Console / CLI:
aws ec2 terminate-instances --instance-ids <INSTANCE_ID>
aws s3 rm s3://<your-prototype-bucket>/approved-artifacts/ --recursive
aws s3 rb s3://<your-prototype-bucket>
```
