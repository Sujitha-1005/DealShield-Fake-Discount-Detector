document.addEventListener('DOMContentLoaded', () => {
    // Input validation or decorative scripts can go here

    // Add hover effect to form inputs
    const inputs = document.querySelectorAll('.form-input');

    inputs.forEach(input => {
        input.addEventListener('focus', () => {
            input.parentElement.classList.add('focused');
        });

        input.addEventListener('blur', () => {
            input.parentElement.classList.remove('focused');
        });
    });

    // Animate result bar if present
    const barFill = document.querySelector('.confidence-bar-fill');
    if (barFill) {
        const width = barFill.getAttribute('data-width');
        setTimeout(() => {
            barFill.style.width = width + '%';
        }, 300);
    }
});
