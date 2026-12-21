# Deck design

The light 16:9 deck uses forest green for the shared structure and warm gold for convergence questions. The cover pairs the module and team roster with an overlay of a classifier’s first and final decision boundaries. Dashed and solid lines distinguish the boundaries. Circles and squares distinguish the classes.

The update equation, workload table, and member slides have distinct layouts. Each member slide uses the same layout for optimizer, landscape, and anchor question. In the recap, arrow labels name limitations and optimizer boxes describe changes to the update rule. The closing slide pairs the invitation for questions with a contour illustration of steps approaching a minimum.

Slide content is editable Markdown with KaTeX equations. The classifier, optimizer map, adaptive flow, and closing illustration are editable Vue components. The adaptive flow reuses the map’s boxes and arrow labels to draw one step of the GD → AdaGrad → Adam → AdamW branch per slide, with AdaGrad and Momentum merging into Adam, and the whole branch on the summary slide. Problem-to-solution chains use gold boxes for problems and a green box for the solution. The P17 results chart is a Vue component holding the seed-0 ratios; amber marks GD, green marks RMSProp, a dashed gray line marks RMSProp measured with the raw Hessian, and a pale green band marks $0.9\le r\le 1.1$ around the dashed stability limit $r=1$. Presenter notes carry setup, assumptions, and individual speaking points.

On the update slide, dark green marks the weights, slate blue (`--mc-step-700`) the step size $\eta_t$, and dark gold the direction $p_t$. The equation sits over a contour background in the closing slide’s style. The path is computed gradient descent on the drawn quadratic, so step lengths shrink realistically; one step carries “where?” on its direction arrow and “how quickly?” on its length.

The cover and closing slide use the deck’s plain warm paper background. The closing illustration uses a pale green panel with a gold path.

The deck uses Arial with Liberation Sans as a metric-compatible fallback. Headings are dark forest green, body text is charcoal, and captions and secondary details use a muted gray-green. Regular weight is the default. Use bold for headings, names, and short labels that help readers scan, and italics for inline emphasis. KaTeX typesets the equations.

| Level | Size on the 980 px canvas | Use |
| --- | ---: | --- |
| Display | 44 px | Cover and closing slide titles |
| Title | 34 px | Main slide heading |
| Normal | 22 px | Main copy, subheadings, equations, names, and figure headings |
| Note | 17 px | Supporting descriptions, diagram annotations, legends, IDs, and footers |

Use the four shared sizes in `styles/index.css`. Weight, emphasis, and spacing can vary within each size. Green and gold also appear on borders, backgrounds, and diagrams.
