# Deck design

The deck uses Arial with Liberation Sans as a metric-compatible fallback. Headings are dark forest green, body text is charcoal, and captions and secondary details use a muted gray-green. Regular weight is the default. Use bold for headings, names, and short labels that help readers scan, and italics for inline emphasis. KaTeX typesets the equations.

| Level | Size on the 980 px canvas | Use |
| --- | ---: | --- |
| Title | 44 px | Main slide heading |
| Normal | 22 px | Main copy, subheadings, equations, names, and figure headings |
| Note | 17 px | Supporting descriptions, diagram annotations, legends, IDs, and footers |

Use the three shared sizes in `styles/index.css`. Weight, emphasis, and spacing can vary within each size. Green and gold also appear on borders, backgrounds, and diagrams.

On the update slide, dark green marks the weights, slate blue (`--mc-step-700`) the step size $\eta_t$, and dark gold the direction $p_t$. The equation sits over a contour background in the closing slide’s style. The path is computed gradient descent on the drawn quadratic, so step lengths shrink realistically; one step carries “where?” on its direction arrow and “how quickly?” on its length.
