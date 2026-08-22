// JS puro (sem jQuery) do simulador de análise de sentimentos.
// Cuida da navegação entre abas, busca de tópicos/tweets na API do Flask
// e do compositor da aba "Para Você", que guarda os posts no localStorage.

const CHAVE_LOCALSTORAGE = "meusTweets";

let topicosAtuais = [];

// peso de cada faixa pro índice de sentimento ponderado (igual ao do backend)
const PESO_FAIXA = { positivo: 1, neutro: 0, negativo: -1 };

// textos explicativos dos tooltips de índice de sentimento. Montados em JS,
// com \n de verdade, em vez de direto no HTML, pra não ter que lidar com
// indentação do template sendo preservada pelo white-space:pre-line
const TEXTO_TOOLTIP_INDICE_TOPICO =
  "Como interpretar o índice do tópico:\n\n" +
  "1. Cada tweet é classificado como Positivo, Neutro ou Negativo.\n" +
  "2. A classe recebe um peso: +1, 0 ou -1.\n" +
  "3. O peso é multiplicado pela confiança do modelo.\n" +
  "4. A média das contribuições é convertida para a escala de -100 a +100.\n\n" +
  "Classificação final:\n" +
  "- Abaixo de -5: Negativo\n" +
  "- De -5 a +5: Neutro\n" +
  "- Acima de +5: Positivo\n\n" +
  "Quanto mais distante de zero, mais forte é a tendência geral.";

const TEXTO_TOOLTIP_INDICE_PERFIL =
  "Como interpretar o índice do seu perfil:\n\n" +
  "1. Cada post é classificado como Positivo, Neutro ou Negativo.\n" +
  "2. A classe recebe um peso: +1, 0 ou -1.\n" +
  "3. O peso é multiplicado pela confiança do modelo.\n" +
  "4. A média das contribuições dos seus posts forma o índice final.\n\n" +
  "Classificação final:\n" +
  "- Abaixo de -5: Negativo\n" +
  "- De -5 a +5: Neutro\n" +
  "- Acima de +5: Positivo\n\n" +
  "Um valor próximo de zero indica equilíbrio entre as contribuições.";

// staticPlot desliga TODA interatividade do Plotly (zoom, pan, tooltip
// nativo, barra de ferramentas) -- os gráficos aqui são só decorativos,
// quem quiser detalhe usa os badges/tooltips próprios da interface
const PLOTLY_CONFIG = { staticPlot: true };

// IDs dos gráficos Plotly da tela de detalhe. O gráfico de perfil usa
// Chart.js e, por isso, não participa do redimensionamento do Plotly.
const IDS_GRAFICOS_PLOTLY = ["grafico-pizza", "grafico-gauge-topico"];

function desenharGraficoPlotly(idDiv, dados, layout) {
  // Plotly.purge apaga completamente a instância anterior (dados, listeners
  // internos etc). O setTimeout dá um respiro pro navegador terminar de
  // remover o gráfico antigo do DOM antes de criar o novo -- sem essa
  // pausa, trocar de gráfico várias vezes seguidas (ex: clicar rápido entre
  // tópicos) pode deixar sobras visuais do gráfico anterior por baixo
  Plotly.purge(idDiv);
  setTimeout(() => {
    Plotly.newPlot(idDiv, dados, layout, PLOTLY_CONFIG);
    Plotly.relayout(idDiv, { autosize: true });
  }, 150);
}

// reajusta todo gráfico ativo quando a janela muda de tamanho
window.addEventListener("resize", () => {
  IDS_GRAFICOS_PLOTLY.forEach((idDiv) => {
    const elemento = document.getElementById(idDiv);
    if (elemento && elemento.data) {
      Plotly.relayout(idDiv, { autosize: true });
    }
  });
});

// ---------------------------------------------------------------------
// utilidades
// ---------------------------------------------------------------------

function ajustarTooltipHorizontalmente(icone) {
  const tooltip = icone.querySelector(".tooltip-info");
  if (!tooltip) return;

  // Primeiro mede o tooltip na posição padrão, alinhado à esquerda do ícone.
  tooltip.style.setProperty("--ajuste-tooltip-x", "0px");

  window.requestAnimationFrame(() => {
    const margemTela = 16;
    const limites = tooltip.getBoundingClientRect();
    let ajuste = 0;

    // Corrige apenas o eixo horizontal; a posição vertical permanece sempre abaixo.
    if (limites.right > window.innerWidth - margemTela) {
      ajuste -= limites.right - (window.innerWidth - margemTela);
    }
    if (limites.left + ajuste < margemTela) {
      ajuste += margemTela - (limites.left + ajuste);
    }

    tooltip.style.setProperty("--ajuste-tooltip-x", `${ajuste}px`);
  });
}

// A delegação também cobre o tooltip do banner, que é criado dinamicamente.
document.addEventListener("pointerover", (evento) => {
  const icone = evento.target.closest(".icone-info");
  if (icone && !icone.contains(evento.relatedTarget)) {
    ajustarTooltipHorizontalmente(icone);
  }
});

document.addEventListener("focusin", (evento) => {
  const icone = evento.target.closest(".icone-info");
  if (icone) ajustarTooltipHorizontalmente(icone);
});

function formatarNumero(numero) {
  return numero.toLocaleString("pt-BR");
}

function rotuloFaixa(faixa) {
  if (faixa === "positivo") return "Positivo";
  if (faixa === "negativo") return "Negativo";
  return "Neutro";
}

function corFaixa(faixa) {
  if (faixa === "positivo") return "#00ba7c";
  if (faixa === "negativo") return "#f4212e";
  return "#ffd400";
}

function calcularIndiceSentimento(itens) {
  // mesma fórmula do backend (ver calcular_indice_sentimento em app.py):
  // média de (confiança * peso), escalada pra ficar entre -100 e +100
  if (itens.length === 0) return 0;
  const soma = itens.reduce((acumulado, item) => acumulado + item.confianca * PESO_FAIXA[item.faixa], 0);
  return Math.round((soma / itens.length) * 100);
}

function corIndicePerfil(indice) {
  // O perfil local usa as mesmas três faixas explicadas nos tooltips.
  if (indice > 5) return "#00ba7c";
  if (indice < -5) return "#f4212e";
  return "#ffd400";
}

function iconeAcao(tipo) {
  if (tipo === "curtida") {
    return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.6l-1-1a5.5 5.5 0 0 0-7.8 7.8l1 1L12 21l7.8-7.6 1-1a5.5 5.5 0 0 0 0-7.8z"/></svg>';
  }
  return '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><polyline points="17 1 21 5 17 9"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/><polyline points="7 23 3 19 7 15"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/></svg>';
}

// ---------------------------------------------------------------------
// renderização: Em Alta (tópicos)
// ---------------------------------------------------------------------

function renderizarCartaoTopico(topico) {
  const div = document.createElement("div");
  div.className = "cartao-topico";
  div.dataset.topico = topico.nome;

  div.innerHTML = `
    <div class="rotulo-topico">Assunto do momento · ${topico.categoria}</div>
    <div class="nome-topico">${topico.nome}</div>
    <div class="contagem-topico">
      <span class="ponto-sentimento" style="background-color:${topico.sentimento_geral.cor}" title="${topico.sentimento_geral.classe}"></span>
      ${formatarNumero(topico.quantidade_pool)} tweets no pool
    </div>
    <div class="barra-sentimento">
      <div class="segmento-positivo" style="width:${topico.percentual_positivo}%"></div>
      <div class="segmento-neutro" style="width:${topico.percentual_neutro}%"></div>
      <div class="segmento-negativo" style="width:${topico.percentual_negativo}%"></div>
    </div>
  `;

  div.addEventListener("click", () => abrirTopico(topico.nome));
  return div;
}

function renderizarListaTopicos(topicos) {
  topicosAtuais = topicos;

  const lista = document.getElementById("lista-topicos");
  lista.innerHTML = "";
  topicos.forEach((topico) => lista.appendChild(renderizarCartaoTopico(topico)));

  const listaLateral = document.getElementById("lista-tendencias-lateral");
  listaLateral.innerHTML = "";
  topicos.slice(0, 5).forEach((topico) => {
    const item = document.createElement("div");
    item.className = "item-tendencia";
    item.innerHTML = `
      <div class="categoria-tendencia">${topico.categoria} · Assunto do momento</div>
      <div class="nome-tendencia">${topico.nome}</div>
      <div class="contagem-tendencia">
        <span class="ponto-sentimento" style="background-color:${topico.sentimento_geral.cor}" title="${topico.sentimento_geral.classe}"></span>
        ${formatarNumero(topico.quantidade_pool)} tweets
      </div>
    `;
    item.addEventListener("click", () => abrirTopico(topico.nome));
    listaLateral.appendChild(item);
  });
}

async function atualizarTopicos(botao) {
  if (botao) botao.classList.add("girando");
  try {
    const resposta = await fetch("/refresh", { method: "POST" });
    const dados = await resposta.json();
    renderizarListaTopicos(dados.topicos);
  } finally {
    if (botao) setTimeout(() => botao.classList.remove("girando"), 600);
  }
}

// ---------------------------------------------------------------------
// detalhe do tópico
// ---------------------------------------------------------------------

function renderizarCartaoTweet(tweet, aoExcluir) {
  const div = document.createElement("div");
  div.className = "cartao-tweet";

  div.innerHTML = `
    <div class="avatar">${tweet.iniciais}</div>
    <div class="corpo-tweet">
      <div class="cabecalho-tweet">
        <span class="nome-exibicao-tweet">${tweet.nome_exibicao}</span>
        <span class="handle-tweet">${tweet.handle}</span>
        <span class="handle-tweet">·</span>
        <span class="tempo-tweet">${tweet.tempo}</span>
      </div>
      <div class="texto-tweet"></div>
      <div class="rodape-tweet">
        <span class="acao-tweet">${iconeAcao("retweet")} ${formatarNumero(tweet.retweets)}</span>
        <span class="acao-tweet">${iconeAcao("curtida")} ${formatarNumero(tweet.curtidas)}</span>
        <span class="badge-sentimento badge-${tweet.faixa}">${rotuloFaixa(tweet.faixa)} · ${Math.round(tweet.confianca * 100)}%</span>
        ${aoExcluir ? '<button class="botao-excluir-tweet" title="Excluir"><svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2"><line x1="18" y1="6" x2="6" y2="18"/><line x1="6" y1="6" x2="18" y2="18"/></svg></button>' : ""}
      </div>
    </div>
  `;

  // texto via textContent pra não correr risco de HTML/script escondido no tweet
  div.querySelector(".texto-tweet").textContent = tweet.texto;

  if (aoExcluir) {
    div.querySelector(".botao-excluir-tweet").addEventListener("click", (evento) => {
      evento.stopPropagation();
      aoExcluir();
      div.remove();
    });
  }

  return div;
}

async function abrirTopico(nomeTopico) {
  const resposta = await fetch(`/topic/${encodeURIComponent(nomeTopico)}`);
  const dados = await resposta.json();

  document.getElementById("titulo-detalhe").textContent = dados.nome;

  // alerta e gráficos vêm ANTES da lista de tweets no layout (ver index.html),
  // então já deixamos tudo pronto antes de popular a lista
  const sentimentoGeral = dados.resumo.sentimento_geral;
  renderizarAlerta(sentimentoGeral, dados.resumo);
  desenharPizzaTopico(dados.resumo);
  desenharGaugeIndice(
    "grafico-gauge-topico",
    sentimentoGeral.valor_medidor,
    sentimentoGeral.cor
  );

  const lista = document.getElementById("lista-tweets-topico");
  lista.innerHTML = "";

  if (dados.tweets.length === 0) {
    const aviso = document.createElement("p");
    aviso.style.padding = "16px";
    aviso.style.color = "#71767b";
    aviso.textContent = "Não há tweets reais no pool de holdout que batam com esse tópico.";
    lista.appendChild(aviso);
  } else {
    dados.tweets.forEach((tweet) => lista.appendChild(renderizarCartaoTweet(tweet, null)));
  }

  mostrarSecao("detalhe");
}

// ícone de alerta (usado só no banner vermelho) -- sem emoji, é um SVG
const ICONE_ALERTA =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
  '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/>' +
  '<line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/></svg>';

const ICONE_INFO =
  '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">' +
  '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>';

// monta o texto do tooltip do alerta, com os números REAIS do tópico (não é
// texto fixo): conta quantos tweets de cada faixa e a confiança média de
// cada uma, pra explicar por que o índice pondera diferente de uma simples
// contagem de tweets positivos/negativos
function construirTextoTooltipAlerta(resumo) {
  const rotuloClassificacao = resumo.sentimento_geral.classe;
  const indice = resumo.sentimento_geral.valor_medidor;
  const sinal = indice > 0 ? "+" : "";
  const pct = (valor) => Math.round(valor * 100);
  const totalTweets = resumo.positivos + resumo.neutros + resumo.negativos;

  return (
    `Por que o resultado geral é ${rotuloClassificacao}?\n\n` +
    `Foram analisados ${totalTweets} tweets. Cada um contribui para o índice de acordo com a classe e a confiança do modelo:\n` +
    `- Positivo: soma a confiança ao resultado\n` +
    `- Negativo: subtrai a confiança do resultado\n` +
    `- Neutro: não altera o resultado\n\n` +
    `Distribuição analisada:\n` +
    `- Positivos: ${resumo.positivos} (confiança média: ${pct(resumo.confianca_media_positivo)}%)\n` +
    `- Negativos: ${resumo.negativos} (confiança média: ${pct(resumo.confianca_media_negativo)}%)\n` +
    `- Neutros: ${resumo.neutros} (confiança média: ${pct(resumo.confianca_media_neutro)}%)\n\n` +
    `Índice final: ${sinal}${indice}\n` +
    `Regra: abaixo de -5 é Negativo; de -5 a +5 é Neutro; acima de +5 é Positivo.\n\n` +
    `A classificação geral usa o índice ponderado, não apenas a maior porcentagem.`
  );
}

function renderizarAlerta(sentimentoGeral, resumo) {
  const container = document.getElementById("alerta-topico");

  container.className = `alerta-sentimento alerta-${sentimentoGeral.tipo}`;
  container.innerHTML =
    (sentimentoGeral.tipo === "negativo" ? ICONE_ALERTA : "") +
    '<span class="alerta-texto"></span>' +
    `<span class="icone-info" tabindex="0">${ICONE_INFO}<span class="tooltip-info"></span></span>`;

  container.querySelector(".alerta-texto").textContent = sentimentoGeral.texto_badge;
  container.querySelector(".tooltip-info").textContent = construirTextoTooltipAlerta(resumo);
}

function desenharPizzaTopico(resumo) {
  const dados = [{
    type: "pie",
    hole: 0.4, // rosca (donut), não pizza cheia
    labels: ["Positivo", "Neutro", "Negativo"],
    values: [resumo.positivos, resumo.neutros, resumo.negativos],
    marker: { colors: ["#00ba7c", "#ffd400", "#f4212e"] },
    textfont: { color: "#e7e9ea" },
  }];

  const layout = {
    paper_bgcolor: "transparent",
    plot_bgcolor: "transparent",
    font: { color: "#e7e9ea" },
    legend: { font: { color: "#e7e9ea" } },
    title: { text: "Distribuição de sentimento", font: { color: "#e7e9ea", size: 14 } },
    margin: { t: 40, b: 10, l: 10, r: 10 },
    height: 280,
  };

  desenharGraficoPlotly("grafico-pizza", dados, layout);
}

function desenharGaugeIndice(idDiv, indice, corSentimento) {
  const dados = [{
    type: "indicator",
    mode: "gauge+number", // sem "delta": só o número central, sem duplicar a info
    value: indice,
    number: { font: { color: "#e7e9ea" } },
    gauge: {
      axis: { range: [-100, 100], tickcolor: "#e7e9ea", tickfont: { color: "#71767b" } },
      bar: { color: corSentimento },
      bgcolor: "transparent",
      borderwidth: 1,
      bordercolor: "#2f3336",
      // As faixas visuais usam os mesmos três intervalos do backend.
      steps: [
        { range: [-100, -5], color: "rgba(244, 33, 46, 0.15)" },
        { range: [-5, 5], color: "rgba(255, 212, 0, 0.12)" },
        { range: [5, 100], color: "rgba(0, 186, 124, 0.15)" },
      ],
    },
  }];

  const layout = {
    paper_bgcolor: "transparent",
    font: { color: "#e7e9ea" },
    margin: { t: 30, b: 10, l: 30, r: 30 },
    height: 220,
  };

  desenharGraficoPlotly(idDiv, dados, layout);
}

// ---------------------------------------------------------------------
// navegação entre seções/abas
// ---------------------------------------------------------------------

function mostrarSecao(nome) {
  document.getElementById("secao-emalta").classList.toggle("oculto", nome !== "emalta");
  document.getElementById("secao-detalhe").classList.toggle("oculto", nome !== "detalhe");
  document.getElementById("secao-paravoce").classList.toggle("oculto", nome !== "paravoce");

  const emAba = nome === "emalta" || nome === "paravoce";
  document.getElementById("aba-emalta").classList.toggle("ativa", emAba && nome === "emalta");
  document.getElementById("aba-paravoce").classList.toggle("ativa", emAba && nome === "paravoce");

  document.querySelectorAll(".item-nav[data-nav]").forEach((link) => {
    link.classList.toggle("ativo", link.dataset.nav === nome);
  });
}

// ---------------------------------------------------------------------
// Para Você: compor, listar e apagar tweets (localStorage)
// ---------------------------------------------------------------------

function carregarMeusTweets() {
  try {
    return JSON.parse(localStorage.getItem(CHAVE_LOCALSTORAGE)) || [];
  } catch {
    return [];
  }
}

function salvarMeusTweets(tweets) {
  localStorage.setItem(CHAVE_LOCALSTORAGE, JSON.stringify(tweets));
}

function renderizarMeusTweets() {
  const tweets = carregarMeusTweets();
  const lista = document.getElementById("lista-meus-tweets");
  lista.innerHTML = "";

  tweets
    .slice()
    .reverse()
    .forEach((tweet) => {
      const cartao = renderizarCartaoTweet(
        {
          iniciais: "EU",
          nome_exibicao: "Você",
          handle: "@voce",
          tempo: "agora",
          texto: tweet.texto,
          faixa: tweet.faixa,
          confianca: tweet.confianca,
          curtidas: 0,
          retweets: 0,
        },
        () => {
          const restantes = carregarMeusTweets().filter((t) => t.id !== tweet.id);
          salvarMeusTweets(restantes);
          desenharGraficoPerfil();
        }
      );
      lista.appendChild(cartao);
    });

  desenharGraficoPerfil();
}

function desenharGraficoPerfil() {
  const tweets = carregarMeusTweets();
  const contagem = { positivo: 0, neutro: 0, negativo: 0 };
  tweets.forEach((t) => { contagem[t.faixa] = (contagem[t.faixa] || 0) + 1; });

  const indice = calcularIndiceSentimento(tweets);
  const elementoTexto = document.getElementById("texto-indice-perfil");
  const sinal = indice > 0 ? "+" : "";
  elementoTexto.textContent = `Seu índice de sentimento: ${sinal}${indice}`;
  elementoTexto.style.color = corIndicePerfil(indice);

  const canvas = document.getElementById("grafico-perfil");
  const ctx = canvas.getContext("2d");
  const config = {
    type: "bar",
    data: {
      labels: ["Positivo", "Neutro", "Negativo"],
      datasets: [{
        data: [contagem.positivo, contagem.neutro, contagem.negativo],
        backgroundColor: ["#00ba7c", "#ffd400", "#f4212e"],
        borderWidth: 0,
        borderRadius: 4,
        barThickness: 18,
      }],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      animation: false,
      plugins: {
        legend: { display: false },
        tooltip: { enabled: false },
      },
      scales: {
        x: { beginAtZero: true, ticks: { color: "#71767b", precision: 0, stepSize: 1 }, grid: { color: "#2f3336" }, border: { display: false } },
        y: { ticks: { color: "#e7e9ea" }, grid: { display: false }, border: { display: false } },
      },
    },
  };

  // Evita sobreposição de canvas ao atualizar, excluir ou publicar um tweet.
  if (window.graficoPerfil) {
    window.graficoPerfil.destroy();
  }
  window.graficoPerfil = new Chart(ctx, config);
}

async function postarMeuTweet() {
  const campo = document.getElementById("campo-compor");
  const texto = campo.value.trim();
  if (!texto) return;

  const botao = document.getElementById("botao-postar-tweet");
  botao.disabled = true;

  try {
    const resposta = await fetch("/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ texto }),
    });

    if (!resposta.ok) return;
    const dados = await resposta.json();

    const tweets = carregarMeusTweets();
    tweets.push({
      id: Date.now(),
      texto,
      faixa: dados.faixa,
      confianca: dados.confianca,
    });
    salvarMeusTweets(tweets);

    campo.value = "";
    atualizarContadorCaracteres();
    renderizarMeusTweets();
  } finally {
    botao.disabled = campo.value.trim().length === 0;
  }
}

function atualizarContadorCaracteres() {
  const campo = document.getElementById("campo-compor");
  const contador = document.getElementById("contador-caracteres");
  const restantes = 280 - campo.value.length;

  contador.textContent = restantes;
  contador.classList.toggle("perto-limite", restantes <= 20 && restantes > 0);
  contador.classList.toggle("no-limite", restantes <= 0);

  document.getElementById("botao-postar-tweet").disabled = campo.value.trim().length === 0 || restantes < 0;
}

// ---------------------------------------------------------------------
// inicialização
// ---------------------------------------------------------------------

function inicializar() {
  const dadosIniciais = JSON.parse(document.getElementById("dados-iniciais").textContent);
  const abaInicial = document.getElementById("aba-inicial").textContent.trim();

  document.getElementById("tooltip-indice-topico").textContent = TEXTO_TOOLTIP_INDICE_TOPICO;
  document.getElementById("tooltip-indice-perfil").textContent = TEXTO_TOOLTIP_INDICE_PERFIL;

  renderizarListaTopicos(dadosIniciais);
  mostrarSecao(abaInicial === "paravoce" ? "paravoce" : "emalta");

  document.getElementById("aba-emalta").addEventListener("click", () => mostrarSecao("emalta"));
  document.getElementById("aba-paravoce").addEventListener("click", () => mostrarSecao("paravoce"));
  document.getElementById("botao-voltar").addEventListener("click", () => mostrarSecao("emalta"));

  document.getElementById("botao-atualizar").addEventListener("click", (evento) => {
    atualizarTopicos(evento.currentTarget);
  });

  document.getElementById("botao-postar").addEventListener("click", () => {
    mostrarSecao("paravoce");
    document.getElementById("campo-compor").focus();
  });

  document.getElementById("botao-mostrar-mais").addEventListener("click", () => {
    mostrarSecao("emalta");
    window.scrollTo({ top: 0, behavior: "smooth" });
  });

  const campoCompor = document.getElementById("campo-compor");
  campoCompor.addEventListener("input", atualizarContadorCaracteres);
  document.getElementById("botao-postar-tweet").addEventListener("click", postarMeuTweet);

  atualizarContadorCaracteres();
  renderizarMeusTweets();
}

document.addEventListener("DOMContentLoaded", inicializar);
