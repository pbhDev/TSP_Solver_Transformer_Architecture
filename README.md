### TSP Solver using Transformer Architecture
A neural network-based solution for solving the Traveling Salesman Problem (TSP) using a transformer architecture. This implementation focuses on efficient route optimization for delivery and logistics applications.
Overview
This project implements a transformer-based neural network that learns to solve TSP instances. The model combines coordinate embeddings with distance information to predict optimal tours, achieving competitive results compared to traditional greedy algorithms.
### Key Features

Transformer-based architecture for TSP solving
Distance-aware attention mechanisms
Real city coordinate support
Comprehensive visualization tools


### Project Structure


C000_ROOT_DIR_OF_PROJECT/
├── src/                   	# Main source code
│   ├── models/          	# Neural network models
│   ├── data/               # Data handling and preprocessing
│   ├── training/          	# Training functionality
│   └── visualization/      # Visualization tools
├── configs/               	# Configuration files
├── data/                  	# Data storage
│   ├── raw/                # Raw city data
│   └── processed/          # Processed data
├── logs/                	# Training outputs
├── scripts/                # Utility scripts (evaluate, train)
├── START_HERE              <-- START_HERE (Run this notebook file to get the option to train or evaluate the model)
├── README.md 		        # Instructions on how to start the project		
└── Requirements.txt	    # Software and other requirements 


### Installation
    ## Requirement: jupyter>=1.0.0 or any Notebook runner.
Unzip C000_ROOT_DIR_OF_PROJECT.zip
Open a Jypiter Notebook editor. This model was trained mostly using JupiterLab.
Navigate into the "C000_ROOT_DIR_OF_PROJECT" directory
double-click on START_HERE.ipynb 
Run the cell containing the module create_interface()


### Usage

### Training a new Model Or Evaluate a saved one
By default, the software will create random city coordinates.
If the user wants to train the model on real world data, 
a csv providing latitude and longitude city coordinates is needed
(See Data preparation on how to create such a file.)
## Train with default configuration
    ## 1 - Run the Notebook file named START_HERE.ipynb in the main directory
    ## 2 - check the box "Train new model" or "Evaluate saved model"
    ## 3 - Click on the button "SUBMIT"

## Train with custom configuration
    ## 1 - Run the Notebook file named START_HERE.ipynb in the main directory
    ## 2 - Change the default information in the Graghical User Interface as needed
    ## 3 - check the box "Train new model" or "Evaluate saved model"
    ## 4 - Clcik on the button "SUBMIT"
NOTE : the configuration file is located in configs/config.py 


## Data Preparation
Example: 
    # The file data/input_cities.csv is a 
    # LIST OF CALIFORNIA CITIES FROM https://www.cdtfa.ca.gov/taxes-and-fees/rates.aspx
    # Select and copy the list, paste into a Google spreadsheet. 
    # Delete unnecessary columns. Rename some columns if needed.
    # Go to File > Download > Command Separated Values (.csv)
    # To get the API, go to opencagedata.com , 
    # sign up (if new user), answer the questions relative to the sign-up process. 
    # The API will be emailed to the user few seconds after the sign-up is over.
    # to learn how to user the API, consult this page https://opencagedata.com/api#quickstart
    # Once input_cities.csv is in place, open the file data/data_craping.ipynb and run the Notebook cell containing the following module
    
    ### fetch_coordinates_one_by_one("input_cities.csv", "raw/cities_data_long_lat.csv", api_key)

## Work Environment
The model was trained using 
- a Macbook Pro M1 Max, 32GB RAM, 10‑core CPU and 32‑core GPU
- JupyterLab Version 4.2.5

-- Results
Our model achieves competitive performance compared to traditional heuristic approaches:

Average tour length reduction: up to 10% compared to traditional greedy algorithms when real world data are provided.
Can be used on larger problem instances by getting the model to solve smaller clusters


Contact
bhelles@wgu.edu 
