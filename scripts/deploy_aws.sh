#!/bin/bash

# AWS Deployment Script for Customer Churn Prediction System
# This script deploys the application to AWS using ECS, RDS, and other AWS services

set -e

# Configuration
AWS_REGION="us-west-2"
ECR_REPOSITORY="churn-prediction"
ECS_CLUSTER="churn-prediction-cluster"
ECS_SERVICE="churn-prediction-service"
RDS_INSTANCE="churn-prediction-db"
S3_BUCKET="churn-prediction-data"
VPC_ID=""
SUBNET_IDS=""
SECURITY_GROUP_ID=""

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Logging functions
log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check prerequisites
check_prerequisites() {
    log_info "Checking prerequisites..."
    
    # Check AWS CLI
    if ! command -v aws &> /dev/null; then
        log_error "AWS CLI is not installed. Please install it first."
        exit 1
    fi
    
    # Check Docker
    if ! command -v docker &> /dev/null; then
        log_error "Docker is not installed. Please install it first."
        exit 1
    fi
    
    # Check if logged in to AWS
    if ! aws sts get-caller-identity &> /dev/null; then
        log_error "Not logged in to AWS. Please run 'aws configure' first."
        exit 1
    fi
    
    log_info "Prerequisites check passed."
}

# Create ECR repository
create_ecr_repository() {
    log_info "Creating ECR repository..."
    
    if aws ecr describe-repositories --repository-names $ECR_REPOSITORY --region $AWS_REGION &> /dev/null; then
        log_info "ECR repository $ECR_REPOSITORY already exists."
    else
        aws ecr create-repository --repository-name $ECR_REPOSITORY --region $AWS_REGION
        log_info "ECR repository $ECR_REPOSITORY created."
    fi
}

# Build and push Docker image
build_and_push_image() {
    log_info "Building and pushing Docker image..."
    
    # Get ECR login token
    aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $(aws sts get-caller-identity --query Account --output text).dkr.ecr.$AWS_REGION.amazonaws.com
    
    # Build image
    docker build -t $ECR_REPOSITORY .
    
    # Tag image
    ECR_URI=$(aws sts get-caller-identity --query Account --output text).dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY:latest
    docker tag $ECR_REPOSITORY:latest $ECR_URI
    
    # Push image
    docker push $ECR_URI
    
    log_info "Docker image pushed to ECR: $ECR_URI"
}

# Create RDS instance
create_rds_instance() {
    log_info "Creating RDS instance..."
    
    if aws rds describe-db-instances --db-instance-identifier $RDS_INSTANCE --region $AWS_REGION &> /dev/null; then
        log_info "RDS instance $RDS_INSTANCE already exists."
    else
        aws rds create-db-instance \
            --db-instance-identifier $RDS_INSTANCE \
            --db-instance-class db.t3.micro \
            --engine postgres \
            --master-username churn_user \
            --master-user-password ChurnPassword123! \
            --allocated-storage 20 \
            --vpc-security-group-ids $SECURITY_GROUP_ID \
            --db-subnet-group-name churn-prediction-subnet-group \
            --backup-retention-period 7 \
            --multi-az \
            --region $AWS_REGION
        
        log_info "RDS instance $RDS_INSTANCE created."
    fi
}

# Create S3 bucket
create_s3_bucket() {
    log_info "Creating S3 bucket..."
    
    if aws s3api head-bucket --bucket $S3_BUCKET --region $AWS_REGION &> /dev/null; then
        log_info "S3 bucket $S3_BUCKET already exists."
    else
        aws s3api create-bucket --bucket $S3_BUCKET --region $AWS_REGION
        log_info "S3 bucket $S3_BUCKET created."
    fi
}

# Create ECS cluster
create_ecs_cluster() {
    log_info "Creating ECS cluster..."
    
    if aws ecs describe-clusters --clusters $ECS_CLUSTER --region $AWS_REGION &> /dev/null; then
        log_info "ECS cluster $ECS_CLUSTER already exists."
    else
        aws ecs create-cluster --cluster-name $ECS_CLUSTER --region $AWS_REGION
        log_info "ECS cluster $ECS_CLUSTER created."
    fi
}

# Create task definition
create_task_definition() {
    log_info "Creating ECS task definition..."
    
    ECR_URI=$(aws sts get-caller-identity --query Account --output text).dkr.ecr.$AWS_REGION.amazonaws.com/$ECR_REPOSITORY:latest
    
    cat > task-definition.json << EOF
{
    "family": "churn-prediction-task",
    "networkMode": "awsvpc",
    "requiresCompatibilities": ["FARGATE"],
    "cpu": "512",
    "memory": "1024",
    "executionRoleArn": "arn:aws:iam::$(aws sts get-caller-identity --query Account --output text):role/ecsTaskExecutionRole",
    "containerDefinitions": [
        {
            "name": "churn-prediction-api",
            "image": "$ECR_URI",
            "portMappings": [
                {
                    "containerPort": 8000,
                    "protocol": "tcp"
                }
            ],
            "environment": [
                {
                    "name": "ENVIRONMENT",
                    "value": "production"
                },
                {
                    "name": "DATABASE_URL",
                    "value": "postgresql://churn_user:ChurnPassword123!@$RDS_INSTANCE.$(aws rds describe-db-instances --db-instance-identifier $RDS_INSTANCE --query 'DBInstances[0].Endpoint.Address' --output text):5432/churn_db"
                },
                {
                    "name": "AWS_S3_BUCKET",
                    "value": "$S3_BUCKET"
                }
            ],
            "logConfiguration": {
                "logDriver": "awslogs",
                "options": {
                    "awslogs-group": "/ecs/churn-prediction",
                    "awslogs-region": "$AWS_REGION",
                    "awslogs-stream-prefix": "ecs"
                }
            }
        }
    ]
}
EOF
    
    aws ecs register-task-definition --cli-input-json file://task-definition.json --region $AWS_REGION
    log_info "ECS task definition created."
}

# Create ECS service
create_ecs_service() {
    log_info "Creating ECS service..."
    
    if aws ecs describe-services --cluster $ECS_CLUSTER --services $ECS_SERVICE --region $AWS_REGION &> /dev/null; then
        log_info "ECS service $ECS_SERVICE already exists."
    else
        aws ecs create-service \
            --cluster $ECS_CLUSTER \
            --service-name $ECS_SERVICE \
            --task-definition churn-prediction-task \
            --desired-count 1 \
            --launch-type FARGATE \
            --network-configuration "awsvpcConfiguration={subnets=[$SUBNET_IDS],securityGroups=[$SECURITY_GROUP_ID],assignPublicIp=ENABLED}" \
            --region $AWS_REGION
        
        log_info "ECS service $ECS_SERVICE created."
    fi
}

# Create CloudWatch log group
create_log_group() {
    log_info "Creating CloudWatch log group..."
    
    if aws logs describe-log-groups --log-group-name-prefix "/ecs/churn-prediction" --region $AWS_REGION &> /dev/null; then
        log_info "CloudWatch log group already exists."
    else
        aws logs create-log-group --log-group-name "/ecs/churn-prediction" --region $AWS_REGION
        log_info "CloudWatch log group created."
    fi
}

# Deploy application
deploy_application() {
    log_info "Starting AWS deployment..."
    
    check_prerequisites
    create_ecr_repository
    build_and_push_image
    create_rds_instance
    create_s3_bucket
    create_ecs_cluster
    create_log_group
    create_task_definition
    create_ecs_service
    
    log_info "Deployment completed successfully!"
    log_info "Application is now running on AWS ECS."
    log_info "You can check the status with: aws ecs describe-services --cluster $ECS_CLUSTER --services $ECS_SERVICE --region $AWS_REGION"
}

# Cleanup function
cleanup() {
    log_info "Cleaning up resources..."
    
    # Stop ECS service
    aws ecs update-service --cluster $ECS_CLUSTER --service $ECS_SERVICE --desired-count 0 --region $AWS_REGION
    
    # Delete ECS service
    aws ecs delete-service --cluster $ECS_CLUSTER --service $ECS_SERVICE --region $AWS_REGION
    
    # Delete RDS instance
    aws rds delete-db-instance --db-instance-identifier $RDS_INSTANCE --skip-final-snapshot --region $AWS_REGION
    
    # Delete S3 bucket
    aws s3 rm s3://$S3_BUCKET --recursive
    aws s3api delete-bucket --bucket $S3_BUCKET --region $AWS_REGION
    
    log_info "Cleanup completed."
}

# Main function
main() {
    case "${1:-deploy}" in
        deploy)
            deploy_application
            ;;
        cleanup)
            cleanup
            ;;
        *)
            echo "Usage: $0 {deploy|cleanup}"
            exit 1
            ;;
    esac
}

# Run main function
main "$@"

