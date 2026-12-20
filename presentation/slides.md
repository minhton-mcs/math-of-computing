---
theme: default
title: Optimizer Arena
duration: 15min
layout: cover
colorSchema: light
canvasWidth: 980
aspectRatio: 16/9
transition: fade
themeConfig:
  primary: '#2f5d4a'
fonts:
  provider: none
---

<div class="arena-cover">
  <div class="arena-cover-copy">
    <p class="arena-cover-module">Mathematics of Computing <span>Winter Semester 26</span></p>
    <h1>Optimizer Arena</h1>
    <p class="arena-cover-question">“When does convergence theory predict optimizer behavior?”</p>
    <dl class="team-roster">
      <dt>Instructor:</dt>
      <dd>Dr. Nguyễn Quang</dd>
      <dt>Member:</dt>
      <dd class="team-members">
        <div>Tôn Thất Nhật Minh <span>21026029</span></div>
        <div>Phạm Việt Hoàng <span>21026010</span></div>
        <div>Nguyễn Đức Lộc <span>21026007</span></div>
        <div>Nguyễn Thế Quang <span>21026042</span></div>
        <div>Lê Vũ Thanh Trúc <span>21026022</span></div>
      </dd>
    </dl>
  </div>
  <ClassifierComparison />
</div>

<!--
A model approximates a pattern in the data. The optimizer decides where to move its parameters and how far.

The figure overlays two decision boundaries for the same binary logistic regression model. Circles and squares show the classes of the 24 synthetic training examples. The dashed line is the initial decision boundary. The solid line is the learned boundary, where the model assigns equal probability to both classes. The green and orange regions show the two predicted classes after training.

The trained model uses 80 full-batch GD steps at learning rate 0.5 from initial weights (0.22, −0.65) and intercept 0.01. The chart illustrates the change on training data.

Today we start with gradient descent and introduce widely used momentum and adaptive methods. Their update rules determine where and how far the parameters move at each step.
-->

---
src: ./sections/01-motivation.md
---

---
src: ./sections/02-classical.md
---

---
src: ./sections/03-sgd.md
---

---
src: ./sections/04-rmsprop.md
---

---
src: ./sections/05-adaptive.md
---

---
src: ./sections/06-amsgrad.md
---

---
src: ./sections/07-arena.md
---

---
src: ./sections/08-conclusion.md
---

---
layout: section
class: thank-you
---

<div class="closing-content">
  <div>
    <h1>Thank you for<br> your attention.</h1>
    <p>We welcome any questions.</p>
  </div>
  <ClosingIllustration />
</div>

---
src: ./backup/anchors.md
---
