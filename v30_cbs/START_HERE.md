# Start V30 on CBS

The implementation and ~47 MB private data/source payload are ready locally.
**No cluster job has been submitted.** SSH from this environment timed out.

## 1. Check Access From Your Mac

```bash
ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 ymz2108@research.gsb.columbia.edu
```

If it times out, check VPN/network access. A timeout says nothing about jobs
already running on the cluster.

## 2. Transfer Only This Project

After confirming authorization to store this project's WRDS data there, follow
[README section 1](README.md#1-stage-and-transfer-mac). It creates a private,
separate directory at `/shared/share_mala/ymz2108/lambda-dt-v30` and transfers
only this folder. It does not access Bayes-FM.

## 3. Inspect Before Using GPUs

On the **CBS login node**, after transfer:

```bash
cd /shared/share_mala/ymz2108/lambda-dt-v30
bash inspect_cluster.sh > cluster-inspection.txt 2>&1
less cluster-inspection.txt
```

Then follow [README sections 2-4](README.md#2-inspect-and-install-cbs-login-node):
create your environment, submit CPU preparation jobs, submit the harmless GPU
placement probe, establish the allocated-device mapping, and run one real pilot.

**Do not set GPU 0 just to bypass `allocation.sh`.** A free-looking GPU is not a
reservation. The mapping needs confirmation before training can start.

## 4. Measure, Then Expand

The pilot writes runtime and peak-memory measurements. Start one complete task
before deciding safe concurrency. Default campaign: 24 fits across three seeds,
not hundreds of models. The lambda x RTG grid uses inference only.

Subsequent task submissions, restart commands, progress checks and compact result
downloads are in [README sections 4-6](README.md#4-real-gpu-pilot-then-campaign-cbs-login-node).
Resubmitting the same task resumes compatible checkpoints; it does not retrain
verified completed fits. Laptop disconnection does not stop a scheduled job.
