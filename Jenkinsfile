pipeline {

    // Obraz ML z laboratorium 5 rozszerzony o uv i Git
    agent {
        docker {
            image 'ium-lab8-ml:1.0'
        }
    }

    options {
        // Checkout wykonujemy samodzielnie w osobnym etapie
        skipDefaultCheckout(true)

        // Zapobieganie jednoczesnemu uruchamianiu buildow
        disableConcurrentBuilds()

        // Ograniczenie czasu wykonywania pipeline'u
        timeout(time: 15, unit: 'MINUTES')
    }

    stages {

        // Pobranie aktualnego kodu z repozytorium
        stage('Checkout') {
            steps {
                deleteDir()
                checkout scm
            }
        }

        // Przygotowanie srodowiska Python i zaleznosci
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

        // Weryfikacja formatowania i jakosci kodu
        stage('Lint') {
            steps {
                sh 'uv run ruff format --check .'
                sh 'uv run ruff check .'
            }
        }

        // Uruchomienie testow jednostkowych
        stage('Test') {
            steps {
                sh 'uv run python -m pytest tests -v'
            }
        }
    }
}
