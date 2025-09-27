#!/bin/bash

# Google Cloud Platform Deployment Script for Customer Churn Prediction System
# This script deploys the application to GCP using Cloud Run, Cloud SQL, and other GCP services

set -e

# Configuration
PROJECT_ID="churn-prediction-project"
REGION="us-central1"
SERVICE_NAME="churn-prediction-api"
IMAGE_NAME="churn-prediction"
SQL_INSTANCE="churn-prediction-sql"
SQL_DATABASE="churn_prediction_db"
BUCKET_NAME="churn-prediction-data"
SECRET_NAME="churn-prediction-secrets"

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
    
    # Check gcloud CLI
    if ! command -v gcloud &> /dev/null; then
        log_error "gcloud CLI is not installed. Please install it first."
        exit 1
    fi
    
    # Check Docker
    if ! command -v docker &> /dev/null; then
        log_error "Docker is not installed. Please install it first."
        exit 1
    fi
    
    # Check if logged in to GCP
    if ! gcloud auth list --filter=status:ACTIVE --format="value(account)" | grep -q .; then
        log_error "Not logged in to GCP. Please run 'gcloud auth login' first."
        exit 1
    fi
    
    log_info "Prerequisites check passed."
}

# Set project
set_project() {
    log_info "Setting GCP project..."
    
    gcloud config set project $PROJECT_ID
    log_info "Project set to $PROJECT_ID"
}

# Enable required APIs
enable_apis() {
    log_info "Enabling required APIs..."
    
    gcloud services enable cloudbuild.googleapis.com
    gcloud services enable run.googleapis.com
    gcloud services enable sqladmin.googleapis.com
    gcloud services enable storage.googleapis.com
    gcloud services enable secretmanager.googleapis.com
    
    log_info "Required APIs enabled."
}

# Create Cloud SQL instance
create_sql_instance() {
    log_info "Creating Cloud SQL instance..."
    
    if gcloud sql instances describe $SQL_INSTANCE --format="value(name)" &> /dev/null; then
        log_info "Cloud SQL instance $SQL_INSTANCE already exists."
    else
        gcloud sql instances create $SQL_INSTANCE \
            --database-version=POSTGRES_13 \
            --tier=db-f1-micro \
            --region=$REGION \
            --root-password=ChurnPassword123!
        
        log_info "Cloud SQL instance $SQL_INSTANCE created."
    fi
    
    # Create database
    if gcloud sql databases describe $SQL_DATABASE --instance=$SQL_INSTANCE --format="value(name)" &> /dev/null; then
        log_info "Database $SQL_DATABASE already exists."
    else
        gcloud sql databases create $SQL_DATABASE --instance=$SQL_INSTANCE
        log_info "Database $SQL_DATABASE created."
    fi
}

# Create Cloud Storage bucket
create_storage_bucket() {
    log_info "Creating Cloud Storage bucket..."
    
    if gsutil ls -b gs://$BUCKET_NAME &> /dev/null; then
        log_info "Storage bucket $BUCKET_NAME already exists."
    else
        gsutil mb -l $REGION gs://$BUCKET_NAME
        log_info "Storage bucket $BUCKET_NAME created."
    fi
}

# Create secrets
create_secrets() {
    log_info "Creating secrets..."
    
    # Database password
    if gcloud secrets describe db-password --format="value(name)" &> /dev/null; then
        log_info "Secret db-password already exists."
    else
        echo -n "ChurnPassword123!" | gcloud secrets create db-password --data-file=-
        log_info "Secret db-password created."
    fi
    
    # Database connection string
    DB_CONNECTION_STRING="postgresql://churn_user:ChurnPassword123!@/$SQL_DATABASE?host=/cloudsql/$PROJECT_ID:$REGION:$SQL_INSTANCE"
    if gcloud secrets describe db-connection-string --format="value(name)" &> /dev/null; then
        log_info "Secret db-connection-string already exists."
    else
        echo -n "$DB_CONNECTION_STRING" | gcloud secrets create db-connection-string --data-file=-
        log_info "Secret db-connection-string created."
    fi
}

# Build and push Docker image
build_and_push_image() {
    log_info "Building and pushing Docker image..."
    
    # Build image using Cloud Build
    gcloud builds submit --tag gcr.io/$PROJECT_ID/$IMAGE_NAME .
    
    log_info "Docker image built and pushed to GCR: gcr.io/$PROJECT_ID/$IMAGE_NAME"
}

# Deploy to Cloud Run
deploy_to_cloud_run() {
    log_info "Deploying to Cloud Run..."
    
    gcloud run deploy $SERVICE_NAME \
        --image gcr.io/$PROJECT_ID/$IMAGE_NAME \
        --platform managed \
        --region $REGION \
        --allow-unauthenticated \
        --memory 1Gi \
        --cpu 1 \
        --max-instances 10 \
        --set-env-vars ENVIRONMENT=production \
        --set-env-vars GCP_PROJECT=$PROJECT_ID \
        --set-env-vars GCP_REGION=$REGION \
        --set-env-vars SQL_INSTANCE=$SQL_INSTANCE \
        --set-env-vars SQL_DATABASE=$SQL_DATABASE \
        --set-env-vars BUCKET_NAME=$BUCKET_NAME
    
    log_info "Service deployed to Cloud Run."
}

# Create IAM bindings
create_iam_bindings() {
    log_info "Creating IAM bindings..."
    
    # Get service account
    SERVICE_ACCOUNT=$(gcloud run services describe $SERVICE_NAME --region=$REGION --format="value(spec.template.spec.serviceAccountName)")
    
    # Grant Cloud SQL access
    gcloud projects add-iam-policy-binding $PROJECT_ID \
        --member="serviceAccount:$SERVICE_ACCOUNT" \
        --role="roles/cloudsql.client"
    
    # Grant Storage access
    gcloud projects add-iam-policy-binding $PROJECT_ID \
        --member="serviceAccount:$SERVICE_ACCOUNT" \
        --role="roles/storage.objectAdmin"
    
    # Grant Secret Manager access
    gcloud projects add-iam-policy-binding $PROJECT_ID \
        --member="serviceAccount:$SERVICE_ACCOUNT" \
        --role="roles/secretmanager.secretAccessor"
    
    log_info "IAM bindings created."
}

# Create monitoring and logging
setup_monitoring() {
    log_info "Setting up monitoring and logging..."
    
    # Create log-based metric for API requests
    gcloud logging metrics create api_requests \
        --description="API requests count" \
        --log-filter='resource.type="cloud_run_revision" AND textPayload:"API request"' \
        --metric-type=COUNTER
    
    # Create log-based metric for errors
    gcloud logging metrics create api_errors \
        --description="API errors count" \
        --log-filter='resource.type="cloud_run_revision" AND textPayload:"ERROR"' \
        --metric-type=COUNTER
    
    log_info "Monitoring and logging setup completed."
}

# Deploy application
deploy_application() {
    log_info "Starting GCP deployment..."
    
    check_prerequisites
    set_project
    enable_apis
    create_sql_instance
    create_storage_bucket
    create_secrets
    build_and_push_image
    deploy_to_cloud_run
    create_iam_bindings
    setup_monitoring
    
    log_info "Deployment completed successfully!"
    log_info "Application is now running on Google Cloud Run."
    
    # Get the service URL
    SERVICE_URL=$(gcloud run services describe $SERVICE_NAME --region=$REGION --format="value(status.url)")
    log_info "Application URL: $SERVICE_URL"
    log_info "API Documentation: $SERVICE_URL/docs"
}

# Cleanup function
cleanup() {
    log_info "Cleaning up resources..."
    
    # Delete Cloud Run service
    gcloud run services delete $SERVICE_NAME --region=$REGION --quiet
    
    # Delete Cloud SQL instance
    gcloud sql instances delete $SQL_INSTANCE --quiet
    
    # Delete storage bucket
    gsutil rm -r gs://$BUCKET_NAME
    
    # Delete secrets
    gcloud secrets delete db-password --quiet
    gcloud secrets delete db-connection-string --quiet
    
    # Delete images
    gcloud container images delete gcr.io/$PROJECT_ID/$IMAGE_NAME --quiet
    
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

