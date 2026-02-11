# Docker Instructions for Heart Disease Prediction API

This guide provides step-by-step instructions to build and run the Heart Disease Prediction API using Docker.

# Prerequisites

Before you begin, ensure you have:
- Docker installed on your system ([Download Docker](https://www.docker.com/get-started))
- The trained model file (`model.pkl`) in the project directory
  - If you don't have it, run: `python train-model.py`

# Building the Docker Image

## Step 1: Navigate to the Project Directory

Open your terminal and navigate to the Task directory:

# in bash
{eg:} cd c:\Users\pamuri\OneDrive\Desktop\Reaidy-test\Task


## Step 2: Build the Docker Image

Run the following command to build the Docker image:


# in bash
docker build -t heart-disease-api .


**Command Breakdown:**
- `docker build`: Docker command to build an image
- `-t heart-disease-api`: Tags the image with the name "heart-disease-api"
- `.`: Uses the current directory (where Dockerfile is located)


### Step 3: Verify the Image was Created

Check that your image was successfully built:

# in bash
docker images

You should see `heart-disease-api` in the list.

## Running the Docker Container

### Basic Run Command

Start the container with the following command:

# in bash 
docker run -p 8000:8000 task


**Command Breakdown:**
- `docker run`: Run a container from an image
- `-p 8000:8000`: Map port 8000 on host to port 8000 in container
- `heart-disease-api`: The image name to run