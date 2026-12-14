pipeline {

    // Agent Docker przygotowany w laboratorium 8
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

    // Parametr dostepny podczas uruchamiania buildu
    parameters {
        string(
            name: 'MAX_ITER',
            defaultValue: '1000',
            description: 'Maksymalna liczba iteracji LogisticRegression',
            trim: true
        )
    }

    // Wspolna konfiguracja etapow ML
    environment {
        DATA_PATH = 'data/wine.csv'
        MODEL_PATH = 'models/wine_model.joblib'
        RESULTS_PATH = 'results/wyniki.txt'
        TEST_SIZE = '0.2'
        RANDOM_SEED = '42'
        MODEL_TYPE = 'logistic_regression'

        MAX_ITER = "${params.MAX_ITER ?: '1000'}"

        // Minimalna wymagana jakosc modelu
        MIN_ACCURACY = '0.90'
    }

    stages {

        // ETAP 1 - pobranie aktualnego kodu
        stage('Checkout') {
            steps {
                deleteDir()
                checkout scm
            }
        }

        // ETAP 2 - przygotowanie zaleznosci
        stage('Build') {
            steps {
                sh '''
                    python --version
                    uv --version

                    uv venv --python /usr/local/bin/python .venv

                    uv pip install --link-mode=copy \
                        --python .venv/bin/python \
                        -r requirements.txt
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

        // ETAP 5 - walidacja i podzial danych
        stage('Data prep') {
            steps {
                sh '''
                    echo "Przygotowanie danych ML"

                    uv run python prepare_data.py

                    ls -lh models/prepared_data.joblib
                '''
            }
        }

        // ETAP 6 - trening modelu
        stage('Train') {
            steps {
                withEnv(["MAX_ITER=${params.MAX_ITER}"]) {
                    sh '''
                        echo "Parametr treningu MAX_ITER=$MAX_ITER"

                        uv run python train_prepared.py

                        ls -lh model.pkl
                    '''
                }
            }
        }

        // ETAP 7 - ewaluacja i prog jakosci
        stage('Evaluate') {
            steps {
                sh '''
                    echo "Wymagany prog Accuracy: $MIN_ACCURACY"

                    uv run python evaluate_prepared.py \
                        --min-accuracy "$MIN_ACCURACY"

                    cat metrics.json
                '''
            }
        }
    }

    // Operacje wykonywane po zakonczeniu pipeline'u
    post {

        // Archiwizacja tylko po poprawnym przebiegu
        success {
            sh '''
                test -s model.pkl
                test -s metrics.json
                test -s results/wyniki.txt
            '''

            archiveArtifacts artifacts: 'model.pkl, metrics.json, results/wyniki.txt',
                             fingerprint: true,
                             allowEmptyArchive: false

            echo 'Pipeline ML zakonczony poprawnie.'
            echo 'Model spelnia wymagany prog jakosci.'
            echo 'Model, metryki i raport zostaly zarchiwizowane.'
        }

        // Brak archiwizacji przy niepowodzeniu
        failure {
            echo 'Pipeline ML zakonczony niepowodzeniem.'
            echo 'Model nie zostanie zarchiwizowany.'
        }
    }
}
