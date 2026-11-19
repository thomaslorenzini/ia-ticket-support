const ticketForm = document.querySelector('#ticket-form');
const formMessage = document.querySelector('#form-message');

/** Envoie le formulaire de ticket à l'API et affiche son retour. */
ticketForm.addEventListener('submit', async (event) => {
    event.preventDefault();
    formMessage.textContent = '';

    const formData = new FormData(ticketForm);
    try {
        const response = await fetch('/api/tickets', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(Object.fromEntries(formData)),
        });
        const result = await response.json();

        formMessage.textContent = result.message || 'Une erreur est survenue.';
    } catch {
        formMessage.textContent = 'Impossible de joindre le serveur. Réessayez plus tard.';
    }
});