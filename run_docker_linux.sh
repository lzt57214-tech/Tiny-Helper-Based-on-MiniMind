#!/bin/bash
set -e
DATASET_PATH="$(pwd)/dataset"
CHECKPOINTS_PATH="$(pwd)/checkpoints"
LOGS_PATH="$(pwd)/logs"
CONTAINER_NAME="tiny-helper"
IMAGE_NAME="tiny-helper"

function menu() {
    echo "1. Build Docker image"
    read -p "Build image? (y/n): " build_choice
    if [[ "$build_choice" == "y" || "$build_choice" == "Y" ]]; then
        docker build -t $IMAGE_NAME .
    fi
    echo "2. Run and enter container"
    read -p "Run and enter container? (y/n): " run_choice
    if [[ "$run_choice" == "y" || "$run_choice" == "Y" ]]; then
        if docker inspect -f 'exists' $CONTAINER_NAME &>/dev/null; then
            echo "Container $CONTAINER_NAME already exists."
            read -p "Remove old container and recreate? (y/n): " recreate_choice
            if [[ "$recreate_choice" == "y" || "$recreate_choice" == "Y" ]]; then
                docker rm -f $CONTAINER_NAME
            else
                echo "Keeping existing container. Use option 3 to enter it."
                exit 0
            fi
        fi
        docker run -d --name $CONTAINER_NAME -v "$DATASET_PATH:/app/dataset" -v "$CHECKPOINTS_PATH:/app/checkpoints" -v "$LOGS_PATH:/app/logs" $IMAGE_NAME
        docker exec -it $CONTAINER_NAME /bin/bash
        exit 0
    fi
    echo "3. Enter existing container"
    read -p "Enter existing container? (y/n): " exec_choice
    if [[ "$exec_choice" == "y" || "$exec_choice" == "Y" ]]; then
        if ! docker inspect -f 'exists' $CONTAINER_NAME &>/dev/null; then
            echo "Container $CONTAINER_NAME does not exist. Please use option 2 to create it first."
            exit 0
        fi
        if [[ $(docker inspect -f '{{.State.Running}}' $CONTAINER_NAME 2>/dev/null) != "true" ]]; then
            echo "Container is not running. Starting it..."
            docker start $CONTAINER_NAME
        else
            echo "Container is already running."
        fi
        docker exec -it $CONTAINER_NAME /bin/bash
        exit 0
    fi
    echo "4. Stop container"
    read -p "Stop container? (y/n): " stop_choice
    if [[ "$stop_choice" == "y" || "$stop_choice" == "Y" ]]; then
        docker stop $CONTAINER_NAME
    fi
}

menu
