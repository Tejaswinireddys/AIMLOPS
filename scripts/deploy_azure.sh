#!/bin/bash

# Azure Deployment Script for Customer Churn Prediction System
# This script deploys the application to Azure using Container Instances, Azure Database, and other Azure services

set -e

# Configuration
RESOURCE_GROUP="churn-prediction-rg"
LOCATION="westus2"
CONTAINER_GROUP="churn-prediction-cg"
CONTAINER_NAME="churn-prediction-api"
ACR_NAME="churnpredictionacr"
SQL_SERVER="churn-prediction-sql"
SQL_DATABASE="churn_prediction_db"
STORAGE_ACCOUNT="churnpredictionstorage"
KEY_VAULT="churn-prediction-kv"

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
    
    # Check Azure CLI
    if ! command -v az &> /dev/null; then
        log_error "Azure CLI is not installed. Please install it first."
        exit 1
    fi
    
    # Check Docker
    if ! command -v docker &> /dev/null; then
        log_error "Docker is not installed. Please install it first."
        exit 1
    fi
    
    # Check if logged in to Azure
    if ! az account show &> /dev/null; then
        log_error "Not logged in to Azure. Please run 'az login' first."
        exit 1
    fi
    
    log_info "Prerequisites check passed."
}

# Create resource group
create_resource_group() {
    log_info "Creating resource group..."
    
    if az group show --name $RESOURCE_GROUP --output table &> /dev/null; then
        log_info "Resource group $RESOURCE_GROUP already exists."
    else
        az group create --name $RESOURCE_GROUP --location $LOCATION
        log_info "Resource group $RESOURCE_GROUP created."
    fi
}

# Create Azure Container Registry
create_acr() {
    log_info "Creating Azure Container Registry..."
    
    if az acr show --name $ACR_NAME --resource-group $RESOURCE_GROUP --output table &> /dev/null; then
        log_info "ACR $ACR_NAME already exists."
    else
        az acr create --resource-group $RESOURCE_GROUP --name $ACR_NAME --sku Basic --admin-enabled true
        log_info "ACR $ACR_NAME created."
    fi
}

# Build and push Docker image
build_and_push_image() {
    log_info "Building and pushing Docker image..."
    
    # Login to ACR
    az acr login --name $ACR_NAME
    
    # Build image
    docker build -t $ACR_NAME.azurecr.io/churn-prediction:latest .
    
    # Push image
    docker push $ACR_NAME.azurecr.io/churn-prediction:latest
    
    log_info "Docker image pushed to ACR: $ACR_NAME.azurecr.io/churn-prediction:latest"
}

# Create Azure SQL Database
create_sql_database() {
    log_info "Creating Azure SQL Database..."
    
    if az sql server show --name $SQL_SERVER --resource-group $RESOURCE_GROUP --output table &> /dev/null; then
        log_info "SQL Server $SQL_SERVER already exists."
    else
        az sql server create \
            --name $SQL_SERVER \
            --resource-group $RESOURCE_GROUP \
            --location $LOCATION \
            --admin-user churn_admin \
            --admin-password ChurnPassword123!
        
        log_info "SQL Server $SQL_SERVER created."
    fi
    
    if az sql db show --name $SQL_DATABASE --server $SQL_SERVER --resource-group $RESOURCE_GROUP --output table &> /dev/null; then
        log_info "SQL Database $SQL_DATABASE already exists."
    else
        az sql db create \
            --name $SQL_DATABASE \
            --server $SQL_SERVER \
            --resource-group $RESOURCE_GROUP \
            --service-objective S0
        
        log_info "SQL Database $SQL_DATABASE created."
    fi
}

# Create storage account
create_storage_account() {
    log_info "Creating storage account..."
    
    if az storage account show --name $STORAGE_ACCOUNT --resource-group $RESOURCE_GROUP --output table &> /dev/null; then
        log_info "Storage account $STORAGE_ACCOUNT already exists."
    else
        az storage account create \
            --name $STORAGE_ACCOUNT \
            --resource-group $RESOURCE_GROUP \
            --location $LOCATION \
            --sku Standard_LRS
        
        log_info "Storage account $STORAGE_ACCOUNT created."
    fi
}

# Create Key Vault
create_key_vault() {
    log_info "Creating Key Vault..."
    
    if az keyvault show --name $KEY_VAULT --resource-group $RESOURCE_GROUP --output table &> /dev/null; then
        log_info "Key Vault $KEY_VAULT already exists."
    else
        az keyvault create \
            --name $KEY_VAULT \
            --resource-group $RESOURCE_GROUP \
            --location $LOCATION
        
        log_info "Key Vault $KEY_VAULT created."
    fi
}

# Create container group
create_container_group() {
    log_info "Creating container group..."
    
    if az container show --name $CONTAINER_GROUP --resource-group $RESOURCE_GROUP --output table &> /dev/null; then
        log_info "Container group $CONTAINER_GROUP already exists."
    else
        az container create \
            --name $CONTAINER_GROUP \
            --resource-group $RESOURCE_GROUP \
            --image $ACR_NAME.azurecr.io/churn-prediction:latest \
            --cpu 1 \
            --memory 2 \
            --registry-login-server $ACR_NAME.azurecr.io \
            --registry-username $(az acr credential show --name $ACR_NAME --query username --output tsv) \
            --registry-password $(az acr credential show --name $ACR_NAME --query passwords[0].value --output tsv) \
            --ports 8000 \
            --environment-variables \
                ENVIRONMENT=production \
                DATABASE_URL="postgresql://churn_admin:ChurnPassword123!@$SQL_SERVER.database.windows.net:1433/$SQL_DATABASE" \
                AZURE_STORAGE_ACCOUNT=$STORAGE_ACCOUNT \
            --dns-name-label churn-prediction-api \
            --location $LOCATION
        
        log_info "Container group $CONTAINER_GROUP created."
    fi
}

# Create Application Insights
create_application_insights() {
    log_info "Creating Application Insights..."
    
    APP_INSIGHTS_NAME="churn-prediction-insights"
    
    if az monitor app-insights component show --app $APP_INSIGHTS_NAME --resource-group $RESOURCE_GROUP --output table &> /dev/null; then
        log_info "Application Insights $APP_INSIGHTS_NAME already exists."
    else
        az monitor app-insights component create \
            --app $APP_INSIGHTS_NAME \
            --location $LOCATION \
            --resource-group $RESOURCE_GROUP
        
        log_info "Application Insights $APP_INSIGHTS_NAME created."
    fi
}

# Deploy application
deploy_application() {
    log_info "Starting Azure deployment..."
    
    check_prerequisites
    create_resource_group
    create_acr
    build_and_push_image
    create_sql_database
    create_storage_account
    create_key_vault
    create_application_insights
    create_container_group
    
    log_info "Deployment completed successfully!"
    log_info "Application is now running on Azure Container Instances."
    
    # Get the FQDN
    FQDN=$(az container show --name $CONTAINER_GROUP --resource-group $RESOURCE_GROUP --query ipAddress.fqdn --output tsv)
    log_info "Application URL: http://$FQDN:8000"
    log_info "API Documentation: http://$FQDN:8000/docs"
}

# Cleanup function
cleanup() {
    log_info "Cleaning up resources..."
    
    # Delete container group
    az container delete --name $CONTAINER_GROUP --resource-group $RESOURCE_GROUP --yes
    
    # Delete SQL Database
    az sql db delete --name $SQL_DATABASE --server $SQL_SERVER --resource-group $RESOURCE_GROUP --yes
    
    # Delete SQL Server
    az sql server delete --name $SQL_SERVER --resource-group $RESOURCE_GROUP --yes
    
    # Delete storage account
    az storage account delete --name $STORAGE_ACCOUNT --resource-group $RESOURCE_GROUP --yes
    
    # Delete Key Vault
    az keyvault delete --name $KEY_VAULT --resource-group $RESOURCE_GROUP
    
    # Delete ACR
    az acr delete --name $ACR_NAME --resource-group $RESOURCE_GROUP --yes
    
    # Delete resource group
    az group delete --name $RESOURCE_GROUP --yes
    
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

