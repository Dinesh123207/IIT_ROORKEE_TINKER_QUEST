<p align="center">
  <img src="./assets/readme-hero.svg" width="100%" alt="IIT_ROORKEE_TINKER_QUEST — Project Banner" />
</p>

# IIT Roorkee Tinker Quest Project

## Detailed Summary

Hackathon project submission organized into three modular layers under `PROJECT/`: a **frontend** web app (`PROJECT/frontend/`), a **backend** service (`PROJECT/backend/`), and an ML **model** component (`PROJECT/model/`). *(Replaces the boilerplate Create React App README.)*

## Architecture / Flow Diagram

```mermaid
flowchart LR
  FE["Frontend (PROJECT/frontend/)"] <--> BE["Backend (PROJECT/backend/)"]
  BE <--> ML["Model (PROJECT/model/)"]
```

## Process Flow

```mermaid
flowchart LR
  A["1. User interacts with frontend UI"] --> B["2. Request sent to backend API"]
  B --> C["3. Backend invokes model inference"]
  C --> D["4. Results displayed in frontend"]
```

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend** | JavaScript / React, HTML, CSS (`PROJECT/frontend/`) |
| **Backend** | Service layer (`PROJECT/backend/`) |
| **ML** | Python model (`PROJECT/model/`) |
