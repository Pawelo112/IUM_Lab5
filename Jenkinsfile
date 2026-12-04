pipeline {

    // Agent Docker bazujacy na obrazie ML z laboratorium 5
    agent {
        docker {
            image 'ium-lab8-ml:1.0'
        }
    }

    options {
        skipDefaultCheckout(true)
        disableConcurrentBuilds()
        timeout(time: 15, unit: 'MINUTES')
    }

    stages {

        // ETAP 1 - pobranie aktualnego kodu
        stage('Checkout') {
            steps {
                deleteDir()
                checkout scm
            }
        }

        // ETAP 2 - instalacja zaleznosci przez uv
        stage('Build') {
            steps {
                sh '''
                    python --version
                    uv --version

                    uv venv --python /usr/local/bin/python .venv
                    uv pip install --link-mode=copy --python .venv/bin/python -r requirements.txt
                '''
            }
        }

        // ETAP 3 - kontrola formatowania i jakosci kodu
        stage('Lint') {
            steps {
                sh 'uv run ruff format --check .'
                sh 'uv run ruff check .'
            }
        }

        // ETAP 4 - testy jednostkowe
        stage('Test') {
            steps {
                sh 'uv run python -m pytest tests -v'
            }
        }

        // ETAP 5 - trening i ewaluacja modelu
        stage('Train') {

            environment {
                DATA_PATH = 'data/wine.csv'
                MODEL_PATH = 'models/wine_model.joblib'
                RESULTS_PATH = 'results/wyniki.txt'
                TEST_SIZE = '0.2'
                RANDOM_SEED = '42'
                MODEL_TYPE = 'logistic_regression'
                MAX_ITER = '1000'
            }

            steps {
                sh '''
                    mkdir -p models results

                    uv run python train.py
                    uv run python evaluate.py

                    echo "Zapis modelu w formacie pickle"

                    uv run python -c "import joblib, pickle; from pathlib import Path; model = joblib.load('models/wine_model.joblib'); Path('model.pkl').write_bytes(pickle.dumps(model, protocol=pickle.HIGHEST_PROTOCOL)); print('model.pkl generated')"

                    uv run python -c "import pickle; from pathlib import Path; model = pickle.loads(Path('model.pkl').read_bytes()); print('Model verified:', type(model).__name__)"

                    ls -lh model.pkl
                '''
            }
        }
    }

    // Operacje wykonywane po zakonczeniu pipeline'u
    post {

        // Archiwizacja tylko po poprawnym przebiegu
        success {
            archiveArtifacts artifacts: 'model.pkl, results/wyniki.txt',
                             fingerprint: true,
                             allowEmptyArchive: false

            echo 'Pipeline zakonczony poprawnie.'
            echo 'Model i raport zostaly zarchiwizowane.'
        }

        failure {
            echo 'Pipeline zakonczony niepowodzeniem.'
            echo 'Model nie zostanie zarchiwizowany.'
        }
    }
}

