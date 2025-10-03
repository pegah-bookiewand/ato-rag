# ATO Knowledge Graph RAG System

A Retrieval Augmented Generation (RAG) system built on top of a knowledge graph constructed
from Australian Tax Office (ATO) documents. 
The system processes ATO documentation and creates a knowledge graph and stores it into Neo4j.
The following figure illustrates a sub-graph of the extracted knowledge graph:

<p align="center">
  <img src="images/subkg.svg" alt="Subgraph Example" width="500"/>
</p>

_**Figure 1**: Illustration of the subset of the knowledge graph containing 
the "property" document in `Businesses and organisations/Assets and property`._

## Project Statistics
- **Data Coverage**:
  - 5,375 pages processed
  - 126 documents
  - 19 sub-categories
  - 2 categories
- **Graph Size**:
  - 93,372 nodes
  - 152,908 relationships

## Knowledge Graph Schema

### Node Types
Caption, LastUpdate, SeeAlso, Example, SubSubSubSubSection, SubSection, LinkText, TableText, Note, TableHeader, Document, NoteBlockText, Code, TableOfContentCardSummary, Text, ReferenceText, TableTitle, SubSubSubSection, Section, Date, TableOfContentCard, FindOutAbout, ImportantText, NoteBlock, ExampleText, Category, FormulaText, LinkButton, ExampleTableTitle, LogicalStatement, SubSubSection, SubCategory, SectionSummary.

### Edge Relationship Types

IS_TABLE_OF_CONTENT_CARD_SUMMARY_OF, IS_LINK_BUTTON_OF, IS_NOTE_BLOCK_TEXT_OF, NEXT_SECTION, IS_NOTE_BLOCK_OF, NEXT_TABLE_OF_CONTENT_CARD, IS_SUB_SUB_SECTION_OF, IS_SUB_CATEGORY_OF, IS_LAST_UPDATE_OF, IS_MENTIONED_IN, IS_ADDITION_INFO_FOR, IS_TABLE_TEXT_OF, IS_SUB_SUB_SUB_SECTION_OF, IS_SECTION_OF, IS_TABLE_OF, IS_SUB_SUB_SUB_SUB_SECTION_OF, IS_SUB_SECTION_OF, NEXT_SUB_SUB_SECTION, IS_DOCUMENT_OF, NEXT_CONTENT, IS_FORMULA_TEXT_OF, IS_LAST_UPDATE_DATE_OF, IS_TABLE_HEADER_OF, IS_SECTION_CODE_OF, IS_SECTION_SUMMARY_OF, IS_CONTENT_OF, IS_EXAMPLE_OF, IS_CAPTION_OF, NEXT_SUB_SECTION, IS_EXAMPLE_TEXT_OF, NEXT_SUB_SUB_SUB_SUB_SECTION, NEXT_SUB_SUB_SUB_SECTION.

- **SubCategory → Category**: `IS_SUB_CATEGORY_OF`
- **Document → SubCategory**: `IS_DOCUMENT_OF`
- **Section → Document**: `IS_SECTION_OF`
- **Section → Section (Next)**: `NEXT_SECTION`
- **SectionSummary → Section**: `IS_SECTION_SUMMARY_OF`
- **LastUpdate → Section**: `IS_LAST_UPDATE_OF`
- **Date → Section**: `IS_LAST_UPDATE_DATE_OF`
- **Text → Section**: `IS_CONTENT_OF`
- **Text → Text (Next)**: `NEXT_CONTENT`
- **FindOutAbout → Section**: `IS_ADDITION_INFO_FOR`
- **LinkText → FindOutAbout**: `IS_CONTENT_OF`
- **Example → Section/SubSection**: `IS_EXAMPLE_OF`
- **ExampleText → Example**: `IS_EXAMPLE_TEXT_OF`
- **Note → Section/SubSection**: `IS_CONTENT_OF`
- **ReferenceText → Section/SubSection**: `IS_CONTENT_OF`
- **LogicalStatement → SubSection/SubSubSection**: `IS_CONTENT_OF`
- **SubSection → Section**: `IS_SUB_SECTION_OF`
- **SubSubSection → SubSection/Section**: `IS_SUB_SUB_SECTION_OF`
- **SubSubSubSection → SubSubSection**: `IS_SUB_SUB_SUB_SECTION_OF`
- **SubSubSubSubSection → SubSubSubSection**: `IS_SUB_SUB_SUB_SUB_SECTION_OF`
- **TableTitle → SubSection/Section**: `IS_TABLE_OF`
- **TableHeader → TableTitle**: `IS_TABLE_HEADER_OF`
- **TableText → TableTitle**: `IS_TABLE_TEXT_OF`
- **FormulaText → Section/SubSection**: `IS_FORMULA_TEXT_OF`
- **SeeAlso → Section/SubSection**: `IS_ADDITION_INFO_FOR`
- **LinkButton → Section/SubSection**: `IS_LINK_BUTTON_OF`
- **TableOfContentCard → Section**: `IS_MENTIONED_IN`
- **TableOfContentCardSummary → TableOfContentCard**: `IS_TABLE_OF_CONTENT_CARD_SUMMARY_OF`


## Prerequisites

- Docker and Docker Compose
- Python 3.10+

## Project Structure

```
/
├── docker-compose.yaml                 # Docker composition configuration
├── .env                                # Environment configuration
├── ingestion/             
│   ├── Dockerfile                      # Docker configuration for ingestion service
│   ├── requirements.txt                # Python dependencies
│   ├── config/                         # Configuration files
│   └── src/                            # Source code for ingestion
│       ├── neo4j_utils.py
│       ├── processing_utils.py
│       ├── graph_utils.py
│       ├── ingest_fine_grained.py
│       ├── ingest_coarse_grained.py
│       ├── utils.py
│       └── main.py
├── data/
│   ├── ATO/                            # ATO documents
│   ├── neo4j_data/                     # Neo4j database files
│   └── neo4j_logs/                     # Neo4j log files
└── retrieve/                           # Retrieval system components
```

## Environment Configuration

Create a `.env` file in the root directory with the following configurations:

```env
# Neo4j Credentials
NEO4J_USER=neo4j
NEO4J_PASSWORD=1234567890

# Neo4j Connection URL
NEO4J_URL=bolt://neo4j:7687

# Base Data Directory (absolute path for local development)
BASE_DATA_DIR=/absolute/path/to/ATO_RAG/project/data

# Relative Paths
ATO_DIR=ATO
NEO4J_DATA_DIR=neo4j_data
NEO4J_LOGS_DIR=neo4j_logs

```

### Environment Variables Explained

- `NEO4J_USER`, `NEO4J_PASSWORD`: Credentials for Neo4j database access
- `NEO4J_URL`: Connection URL for Neo4j (uses internal Docker network)
- `BASE_DATA_DIR`: Absolute path to your local data directory
- `ATO_DIR`: Directory containing ATO documents
- `DOCKER_DATA_DIR`: Data Path used within Ingestion Docker container

## Setup and Running

1. Clone the repository:
```bash
git clone git@github.com:amrhssn/ATO_RAG.git
cd ATO_RAG
```

2. Build and start the Docker containers:
```bash
docker-compose up --build -d
```

The system consists of two main services for now:
- `neo4j`: Neo4j database server (accessible at http://localhost:8484)
- `ingestion`: Document processing and knowledge graph construction

## Monitoring Progress

- Neo4j logs are available in `data/neo4j_logs/`
- The ingestion service logs processing progress
- Neo4j browser interface is available at `http://localhost:8484`

## Performance Notes

- Processing time varies based on hardware specifications
- Reference performance (MacBook Pro M1):
  - Node Creation: ~6 minutes
  - Relationship Creation: ~4 hours
  - Total Processing: ~4.25 hours

## Troubleshooting

1. If Neo4j fails to start:
   - Check if ports 8484 and 8687 are available
   - Ensure sufficient memory is allocated to Docker
   - Check Neo4j logs in `data/neo4j_logs/`

2. If ingestion service fails:
   - Verify ATO documents are in the correct location
   - Check Docker logs: `docker logs -f ingestion`
   - Ensure Neo4j is healthy before ingestion starts

## License

## Contact
[amirhossein.nouranizadeh@gmail.com](mailto:amirhossein.nouranizadeh@gmail.com)


### questions for amirhossein
1. how did you come up with the Knowledge Graph Schema and why this structure is useful?
2. how to check the quality of the nodes and edges?
3. how to update the schema based on feedback of users running test queries?
4. is processing pdfs async process?




## Manual Neo4j Installation and Configuration

If the automated Neo4j setup fails during EC2 instance deployment, follow these steps to manually install and configure Neo4j.

### Prerequisites
- SSH access to the bastion host
- SSH access to the Neo4j instance through the bastion host
- AWS CLI configured with appropriate permissions

### Steps

1. **Access the Neo4j Instance**
   ```bash
   # First, SSH to bastion host
   ssh -i ~/.ssh/ssh-tunnel.pem ec2-user@<bastion-public-ip>

   # Then, SSH to Neo4j instance
   ssh -i ~/.ssh/ssh-tunnel.pem ubuntu@<neo4j-private-ip>
   ```

2. **Install Neo4j**
   ```bash
   # Update package list
   sudo apt-get update

   # Install prerequisites
   sudo apt-get install -y wget apt-transport-https software-properties-common

   # Add Neo4j repository
   wget -O - https://debian.neo4j.com/neotechnology.gpg.key | sudo apt-key add -
   echo 'deb https://debian.neo4j.com stable latest' | sudo tee /etc/apt/sources.list.d/neo4j.list

   # Update package list again
   sudo apt-get update

   # Install Neo4j
   sudo apt-get install -y neo4j
   ```

3. **Configure Neo4j**
   ```bash
   # Configure Neo4j to accept remote connections
   sudo sed -i 's/#server.default_listen_address=0.0.0.0/server.default_listen_address=0.0.0.0/' /etc/neo4j/neo4j.conf
   ```

4. **Set Neo4j Password**
   ```bash
   # Stop Neo4j service
   sudo systemctl stop neo4j

   # Get the password from AWS Secrets Manager (run this on your local machine)
   aws secretsmanager get-secret-value \
     --secret-id $(aws secretsmanager list-secrets --query 'SecretList[?contains(Name, `Neo4j`)].Name' --output text) \
     --query 'SecretString' --output text

   # Set the password on Neo4j instance (replace <password> with value from Secrets Manager)
   sudo neo4j-admin dbms set-initial-password '<password>'
   ```

5. **Start and Enable Neo4j Service**
   ```bash
   # Enable Neo4j to start on boot
   sudo systemctl enable neo4j

   # Start Neo4j service
   sudo systemctl start neo4j

   # Verify service is running
   sudo systemctl status neo4j
   ```

6. **Verify Installation**
   ```bash
   # Check if Neo4j is listening on port 7687
   sudo netstat -tulpn | grep 7687
   ```

### Troubleshooting

- If Neo4j fails to start, check logs:
  ```bash
  sudo journalctl -u neo4j -n 50
  ```

- If authentication errors occur in ECS tasks, verify:
  1. The password matches what's in AWS Secrets Manager
  2. Neo4j is accepting remote connections
  3. Security groups allow traffic on port 7687

### Important Notes

- The Neo4j instance must be in a private subnet
- The security group must allow inbound traffic on port 7687 from the ECS tasks
- Always use the same password that's stored in AWS Secrets Manager
- The Neo4j Bolt port (7687) must be accessible from within the VPC