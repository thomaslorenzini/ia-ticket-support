import os
from flask import Flask, jsonify, render_template

app = Flask(
    __name__,
    template_folder='src/web/template',
    static_folder='src/web/static',
)
app.secret_key = os.getenv('SECRET_KEY', 'undefined')

@app.route('/')
def index():
    """Affiche l'interface d'accueil."""
    return render_template('index.html')


@app.get('/api/health')
def api_health():
    """Indique que l'API Flask répond."""
    return jsonify(status='ok')


@app.post('/api/tickets')
def create_ticket():
    """Expose le point d'entrée de création des tickets."""
    return jsonify(
        error='not_implemented',
        message='La création des tickets reste à implémenter.',
    ), 501


if __name__ == '__main__':
    app.run(debug=True)
