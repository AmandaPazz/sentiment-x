// JS puro (sem jQuery) do simulador de análise de sentimentos.
// Cuida da navegação entre abas, busca de tópicos/tweets na API do Flask
// e do compositor da aba "Para Você", que guarda os posts no localStorage.

const CHAVE_LOCALSTORAGE = "meusTweets";

let topicosAtuais = [];
let controladorTopicoAtual = null;
const timersPlotly = {};

// peso de cada faixa para fallback de posts antigos no localStorage
const PESO_FAIXA = { positivo: 1, neutro: 0, negativo: -1 };

const TEXTO_TOOLTIP_INDICE_TOPICO =
  "Como interpretar o índice do tópico:\n\n" +
  "1. O modelo calcula a probabilidade positiva p (de 0 a 1) de cada tweet.\n" +
  "2. A polaridade contínua (2p - 1) varia de -1 a +1, sem saltos na borda neutra.\n" +
  "3. A média das polaridades é convertida para a escala de -100 a +100.\n\n" +
  "Classificação final:\n" +
  "- Abaixo de -5: Negativo\n" +
  "- De -5 a +5: Neutro\n" +
  "- Acima de +5: Positivo\n\n" +
  "Quanto mais distante de zero, mais forte é a tendência geral.";

const TEXTO_TOOLTIP_INDICE_PERFIL =
  "Como interpretar o índice do seu perfil:\n\n" +
  "1. Cada post recebe uma probabilidade positiva p (de 0 a 1).\n" +
  "2. A polaridade contínua (2p - 1) mede o quão positivo ou negativo o texto é.\n" +
  "3. A média das contribuições dos seus posts forma o índice final (-100 a +100).\n\n" +
  "Classificação final:\n" +
  "- Abaixo de -5: Negativo\n" +
  "- De -5 a +5: Neutro\n" +
  "- Acima de +5: Positivo\n\n" +
  "Um valor próximo de zero indica equilíbrio entre as contribuições.";

const PLOTLY_CONFIG = { staticPlot: true };
const IDS_GRAFICOS_PLOTLY = ["grafico-pizza", "grafico-gauge-topico"];

function desenharGraficoPlotly(idDiv, dados, layout) {
  if (timersPlotly[idDiv]) {
    clearTimeout(timersPlotly[idDiv]);
  }
  Plotly.purge(idDiv);
  timersPlotly[idDiv] = setTimeout(() => {
    delete timersPlotly[idDiv];
    const elemento = document.getElementById(idDiv);
    if (!elemento) return;
    Plotly.newPlot(idDiv, dados, layout, PLOTLY_CONFIG);
    Plotly.relayout(idDiv, { autosize: true });
  }, 60);
}

window.addEventListener("resize", () => {
  IDS_GRAFICOS_PLOTLY.forEach((idDiv) => {
    const elemento = document.getElementById(idDiv);
    if (elemento && elemento.data) {
      Plotly.relayout(idDiv, { autosize: true });
    }
  });
});

// ---------------------------------------------------------------------
// utilidades e segurança DOM
// ---------------------------------------------------------------------

function criarElemento(tag, classe, texto) {
  const el = document.createElement(tag);
  if (classe) el.className = classe;
  if (texto !== undefined && texto !== null) el.textContent = String(texto);
  return el;
}

function mostrarErroGlobal(mensagem) {
  const banner = document.getElementById("erro-global");
  const texto = document.getElementById("texto-erro-global");
  if (!banner || !texto) return;
  texto.textContent = mensagem;
  banner.classList.remove("oculto");
}

function ocultarErroGlobal() {
  const banner = document.getElementById("erro-global");
  if (banner) banner.classList.add("oculto");
}

function ajustarTooltipHorizontalmente(icone) {
  const tooltip = icone.querySelector(".tooltip-info");
  if (!tooltip) return;

  tooltip.style.setProperty("--ajuste-tooltip-x", "0px");

  window.requestAnimationFrame(() => {
    const margemTela = 16;
    const limites = tooltip.getBoundingClientRect();
    let ajuste = 0;

    if (limites.right > window.innerWidth - margemTela) {
      ajuste -= limites.right - (window.innerWidth - margemTela);
    }
    if (limites.left + ajuste < margemTela) {
      ajuste += margemTela - (limites.left + ajuste);
    }

    tooltip.style.setProperty("--ajuste-tooltip-x", `${ajuste}px`);
  });
}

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
  return Number(numero || 0).toLocaleString("pt-BR");
}

function formatarTempoRelativo(criadoEm) {
  if (!criadoEm) return "agora";
  const diffSeg = Math.max(0, Math.floor((Date.now() - criadoEm) / 1000));
  if (diffSeg < 60) return "agora";
  const diffMin = Math.floor(diffSeg / 60);
  if (diffMin < 60) return `${diffMin}m`;
  const diffHoras = Math.floor(diffMin / 60);
  if (diffHoras < 24) return `${diffHoras}h`;
  return `${Math.floor(diffHoras / 24)}d`;
}

function rotuloFaixa(faixa) {
  if (faixa === "positivo") return "Positivo";
  if (faixa === "negativo") return "Negativo";
  return "Neutro";
}

function calcularIndiceSentimento(itens) {
  // mesma fórmula contínua do backend (ver calcular_indice_sentimento em app.py)
  if (itens.length === 0) return 0;
  const soma = itens.reduce((acumulado, item) => {
    if (typeof item.probabilidade_positiva === "number") {
      return acumulado + (2 * item.probabilidade_positiva - 1);
    }
    return acumulado + item.confianca * (PESO_FAIXA[item.faixa] || 0);
  }, 0);
  return Math.round((soma / itens.length) * 1000) / 10;
}

function corIndicePerfil(indice) {
  if (indice > 5) return "#00ba7c";
  if (indice < -5) return "#f4212e";
  return "#ffd400";
}

function criarSvgIcone(tipo) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  svg.setAttribute("viewBox", "0 0 24 24");
  svg.setAttribute("fill", "none");
  svg.setAttribute("stroke", "currentColor");
  svg.setAttribute("stroke-width", "2");
  svg.setAttribute("aria-hidden", "true");

  if (tipo === "curtida") {
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", "M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.6l-1-1a5.5 5.5 0 0 0-7.8 7.8l1 1L12 21l7.8-7.6 1-1a5.5 5.5 0 0 0 0-7.8z");
    svg.appendChild(path);
  } else if (tipo === "retweet") {
    const p1 = document.createElementNS(ns, "polyline");
    p1.setAttribute("points", "17 1 21 5 17 9");
    const path1 = document.createElementNS(ns, "path");
    path1.setAttribute("d", "M3 11V9a4 4 0 0 1 4-4h14");
    const p2 = document.createElementNS(ns, "polyline");
    p2.setAttribute("points", "7 23 3 19 7 15");
    const path2 = document.createElementNS(ns, "path");
    path2.setAttribute("d", "M21 13v2a4 4 0 0 1-4 4H3");
    svg.append(p1, path1, p2, path2);
  } else if (tipo === "excluir") {
    const l1 = document.createElementNS(ns, "line");
    l1.setAttribute("x1", "18"); l1.setAttribute("y1", "6"); l1.setAttribute("x2", "6"); l1.setAttribute("y2", "18");
    const l2 = document.createElementNS(ns, "line");
    l2.setAttribute("x1", "6"); l2.setAttribute("y1", "6"); l2.setAttribute("x2", "18"); l2.setAttribute("y2", "18");
    svg.append(l1, l2);
  } else if (tipo === "alerta") {
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    const path = document.createElementNS(ns, "path");
    path.setAttribute("d", "M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z");
    const l1 = document.createElementNS(ns, "line");
    l1.setAttribute("x1", "12"); l1.setAttribute("y1", "9"); l1.setAttribute("x2", "12"); l1.setAttribute("y2", "13");
    const l2 = document.createElementNS(ns, "line");
    l2.setAttribute("x1", "12"); l2.setAttribute("y1", "17"); l2.setAttribute("x2", "12.01"); l2.setAttribute("y2", "17");
    svg.append(path, l1, l2);
  } else if (tipo === "info") {
    svg.setAttribute("stroke-linecap", "round");
    svg.setAttribute("stroke-linejoin", "round");
    const circle = document.createElementNS(ns, "circle");
    circle.setAttribute("cx", "12"); circle.setAttribute("cy", "12"); circle.setAttribute("r", "10");
    const l1 = document.createElementNS(ns, "line");
    l1.setAttribute("x1", "12"); l1.setAttribute("y1", "16"); l1.setAttribute("x2", "12"); l1.setAttribute("y2", "12");
    const l2 = document.createElementNS(ns, "line");
    l2.setAttribute("x1", "12"); l2.setAttribute("y1", "8"); l2.setAttribute("x2", "12.01"); l2.setAttribute("y2", "8");
    svg.append(circle, l1, l2);
  }
  return svg;
}

// ---------------------------------------------------------------------
// renderização: Em Alta (tópicos)
// ---------------------------------------------------------------------

function textoContagemAmostra(topico) {
  const analisados = topico.quantidade_analisada ?? topico.total_analisado ?? topico.quantidade_pool;
  const pool = topico.quantidade_pool;
  if (analisados < pool) {
    return `${formatarNumero(analisados)} analisados · ${formatarNumero(pool)} no pool`;
  }
  return `${formatarNumero(pool)} tweets no pool`;
}

function renderizarCartaoTopico(topico) {
  const botao = document.createElement("button");
  botao.type = "button";
  botao.className = "cartao-topico";
  botao.dataset.topico = topico.nome;

  const rotulo = criarElemento("div", "rotulo-topico", `Assunto do momento · ${topico.categoria}`);
  const nome = criarElemento("div", "nome-topico", topico.nome);

  const contagem = criarElemento("div", "contagem-topico");
  const ponto = criarElemento("span", "ponto-sentimento");
  ponto.style.backgroundColor = topico.sentimento_geral.cor;
  ponto.title = topico.sentimento_geral.classe;
  contagem.append(ponto, document.createTextNode(textoContagemAmostra(topico)));

  const barra = criarElemento("div", "barra-sentimento");
  const segPos = criarElemento("div", "segmento-positivo");
  segPos.style.width = `${topico.percentual_positivo}%`;
  const segNeu = criarElemento("div", "segmento-neutro");
  segNeu.style.width = `${topico.percentual_neutro}%`;
  const segNeg = criarElemento("div", "segmento-negativo");
  segNeg.style.width = `${topico.percentual_negativo}%`;
  barra.append(segPos, segNeu, segNeg);

  botao.append(rotulo, nome, contagem, barra);
  botao.addEventListener("click", () => abrirTopico(topico.nome));
  return botao;
}

function renderizarListaTopicos(topicos) {
  topicosAtuais = topicos;

  const lista = document.getElementById("lista-topicos");
  lista.textContent = "";
  topicos.forEach((topico) => lista.appendChild(renderizarCartaoTopico(topico)));

  const listaLateral = document.getElementById("lista-tendencias-lateral");
  listaLateral.textContent = "";
  topicos.slice(0, 5).forEach((topico) => {
    const item = document.createElement("button");
    item.type = "button";
    item.className = "item-tendencia";

    const cat = criarElemento("div", "categoria-tendencia", `${topico.categoria} · Assunto do momento`);
    const nome = criarElemento("div", "nome-tendencia", topico.nome);
    const contagem = criarElemento("div", "contagem-tendencia");
    const ponto = criarElemento("span", "ponto-sentimento");
    ponto.style.backgroundColor = topico.sentimento_geral.cor;
    ponto.title = topico.sentimento_geral.classe;
    contagem.append(ponto, document.createTextNode(`${formatarNumero(topico.quantidade_pool)} tweets`));

    item.append(cat, nome, contagem);
    item.addEventListener("click", () => abrirTopico(topico.nome));
    listaLateral.appendChild(item);
  });
}

async function atualizarTopicos(botao) {
  if (botao) {
    botao.classList.add("girando");
    botao.disabled = true;
  }
  ocultarErroGlobal();

  try {
    const resposta = await fetch("/refresh", { method: "POST" });
    if (!resposta.ok) {
      throw new Error(`Erro HTTP ${resposta.status}`);
    }
    const dados = await resposta.json();
    renderizarListaTopicos(dados.topicos);
  } catch {
    mostrarErroGlobal("Não foi possível atualizar os tópicos agora. Tente novamente.");
  } finally {
    if (botao) {
      botao.classList.remove("girando");
      botao.disabled = false;
    }
  }
}

// ---------------------------------------------------------------------
// detalhe do tópico e explicabilidade linear
// ---------------------------------------------------------------------

function renderizarExplicacaoTweet(explicacao) {
  if (!Array.isArray(explicacao) || explicacao.length === 0) return null;

  const container = criarElemento("div", "explicacao-tweet");
  container.appendChild(criarElemento("span", "rotulo-explicacao", "Sinais:"));

  explicacao.forEach((item) => {
    const ehPositivo = item.direcao === "positivo";
    const chip = criarElemento(
      "span",
      `chip-termo ${ehPositivo ? "chip-termo-positivo" : "chip-termo-negativo"}`,
      `${ehPositivo ? "+" : "-"}${item.termo}`
    );
    const peso = typeof item.peso === "number" ? item.peso.toFixed(3) : "";
    chip.title = `Contribuição linear TF-IDF × peso: ${peso}`;
    container.appendChild(chip);
  });

  return container;
}

function renderizarCartaoTweet(tweet, aoExcluir) {
  const div = criarElemento("div", "cartao-tweet");

  const avatar = criarElemento("div", "avatar", tweet.iniciais || "US");
  const corpo = criarElemento("div", "corpo-tweet");

  const cabecalho = criarElemento("div", "cabecalho-tweet");
  cabecalho.append(
    criarElemento("span", "nome-exibicao-tweet", tweet.nome_exibicao),
    criarElemento("span", "handle-tweet", tweet.handle),
    criarElemento("span", "handle-tweet", "·"),
    criarElemento("span", "tempo-tweet", tweet.tempo)
  );

  const texto = criarElemento("div", "texto-tweet", tweet.texto);
  const explicacaoEl = renderizarExplicacaoTweet(tweet.explicacao);

  const rodape = criarElemento("div", "rodape-tweet");

  const spanRt = criarElemento("span", "acao-tweet");
  spanRt.append(criarSvgIcone("retweet"), document.createTextNode(` ${formatarNumero(tweet.retweets)}`));

  const spanCurtida = criarElemento("span", "acao-tweet");
  spanCurtida.append(criarSvgIcone("curtida"), document.createTextNode(` ${formatarNumero(tweet.curtidas)}`));

  const faixaSegura = ["positivo", "neutro", "negativo"].includes(tweet.faixa) ? tweet.faixa : "neutro";
  const badge = criarElemento(
    "span",
    `badge-sentimento badge-${faixaSegura}`,
    `${rotuloFaixa(faixaSegura)} · ${Math.round(Number(tweet.confianca || 0) * 100)}%`
  );

  rodape.append(spanRt, spanCurtida, badge);

  if (aoExcluir) {
    const btnExcluir = document.createElement("button");
    btnExcluir.type = "button";
    btnExcluir.className = "botao-excluir-tweet";
    btnExcluir.title = "Excluir post";
    btnExcluir.setAttribute("aria-label", "Excluir post");
    btnExcluir.appendChild(criarSvgIcone("excluir"));
    btnExcluir.addEventListener("click", (evento) => {
      evento.stopPropagation();
      aoExcluir();
      div.remove();
    });
    rodape.appendChild(btnExcluir);
  }

  corpo.append(cabecalho, texto);
  if (explicacaoEl) corpo.appendChild(explicacaoEl);
  corpo.appendChild(rodape);

  div.append(avatar, corpo);
  return div;
}

async function abrirTopico(nomeTopico, opcoes = {}) {
  const { atualizarHistorico = true } = opcoes;

  if (controladorTopicoAtual) {
    controladorTopicoAtual.abort();
  }
  controladorTopicoAtual = new AbortController();
  const signal = controladorTopicoAtual.signal;

  ocultarErroGlobal();

  const lista = document.getElementById("lista-tweets-topico");
  document.getElementById("titulo-detalhe").textContent = nomeTopico;
  document.getElementById("subtitulo-detalhe").textContent = "Carregando tweets do tópico...";
  document.getElementById("aviso-amostra-pequena").classList.add("oculto");
  lista.textContent = "";
  lista.appendChild(criarElemento("div", "estado-carregando", "Classificando tweets em tempo real..."));

  mostrarSecao("detalhe", { atualizarHistorico, topico: nomeTopico });

  try {
    const resposta = await fetch(`/topic/${encodeURIComponent(nomeTopico)}`, { signal });
    if (!resposta.ok) {
      throw new Error(`Erro HTTP ${resposta.status}`);
    }
    const dados = await resposta.json();
    if (signal.aborted) return;

    const analisados = dados.quantidade_analisada ?? dados.resumo.total_analisado ?? dados.tweets.length;
    const pool = dados.quantidade_pool ?? analisados;
    document.getElementById("titulo-detalhe").textContent = dados.nome;
    document.getElementById("subtitulo-detalhe").textContent =
      `${dados.categoria} · ${formatarNumero(analisados)} tweets analisados (de ${formatarNumero(pool)} no pool)`;

    const avisoPequena = document.getElementById("aviso-amostra-pequena");
    if (dados.resumo.amostra_pequena) {
      avisoPequena.textContent =
        `Amostra reduzida (${formatarNumero(analisados)} tweets disponíveis neste tópico); o índice agregado pode apresentar maior variação.`;
      avisoPequena.classList.remove("oculto");
    } else {
      avisoPequena.classList.add("oculto");
    }

    const sentimentoGeral = dados.resumo.sentimento_geral;
    renderizarAlerta(sentimentoGeral, dados.resumo);
    desenharPizzaTopico(dados.resumo);
    desenharGaugeIndice(
      "grafico-gauge-topico",
      sentimentoGeral.valor_medidor,
      sentimentoGeral.cor
    );

    lista.textContent = "";
    if (dados.tweets.length === 0) {
      const aviso = criarElemento("p", "estado-carregando", "Não há tweets reais no pool de holdout que batam com esse tópico.");
      lista.appendChild(aviso);
    } else {
      dados.tweets.forEach((tweet) => lista.appendChild(renderizarCartaoTweet(tweet, null)));
    }
  } catch (erro) {
    if (erro && erro.name === "AbortError") return;
    lista.textContent = "";
    mostrarErroGlobal("Não foi possível carregar os tweets deste tópico.");
  }
}

function construirTextoTooltipAlerta(resumo) {
  const rotuloClassificacao = resumo.sentimento_geral.classe;
  const indice = resumo.sentimento_geral.valor_medidor;
  const sinal = indice > 0 ? "+" : "";
  const pct = (valor) => Math.round(valor * 100);
  const totalTweets = resumo.total_analisado ?? (resumo.positivos + resumo.neutros + resumo.negativos);

  return (
    `Por que o resultado geral é ${rotuloClassificacao}?\n\n` +
    `Foram analisados ${formatarNumero(totalTweets)} tweets. Cada um contribui com sua polaridade contínua (2p - 1), ponderada pela confiança do modelo:\n` +
    `- Positivo (p ≥ 0,6): contribuição positiva\n` +
    `- Neutro (0,4 < p < 0,6): próximo de zero\n` +
    `- Negativo (p ≤ 0,4): contribuição negativa\n\n` +
    `Distribuição analisada:\n` +
    `- Positivos: ${resumo.positivos} (confiança média: ${pct(resumo.confianca_media_positivo)}%)\n` +
    `- Negativos: ${resumo.negativos} (confiança média: ${pct(resumo.confianca_media_negativo)}%)\n` +
    `- Neutros: ${resumo.neutros} (confiança média: ${pct(resumo.confianca_media_neutro)}%)\n\n` +
    `Índice final: ${sinal}${indice}\n` +
    `Regra: abaixo de -5 é Negativo; de -5 a +5 é Neutro; acima de +5 é Positivo.\n\n` +
    `A classificação geral usa o índice contínuo, não apenas a maior porcentagem.`
  );
}

function renderizarAlerta(sentimentoGeral, resumo) {
  const container = document.getElementById("alerta-topico");
  const tipoSeguro = ["positivo", "neutro", "negativo"].includes(sentimentoGeral.tipo) ? sentimentoGeral.tipo : "neutro";

  container.className = `alerta-sentimento alerta-${tipoSeguro}`;
  container.textContent = "";

  if (tipoSeguro === "negativo") {
    container.appendChild(criarSvgIcone("alerta"));
  }

  const textoEl = criarElemento("span", "alerta-texto", sentimentoGeral.texto_badge);
  const iconeInfo = criarElemento("span", "icone-info");
  iconeInfo.tabIndex = 0;
  iconeInfo.setAttribute("aria-label", "Detalhes do cálculo do sentimento geral");
  iconeInfo.appendChild(criarSvgIcone("info"));
  iconeInfo.appendChild(criarElemento("span", "tooltip-info", construirTextoTooltipAlerta(resumo)));

  container.append(textoEl, iconeInfo);
}

function desenharPizzaTopico(resumo) {
  const dados = [{
    type: "pie",
    hole: 0.4,
    labels: ["Positivo", "Neutro", "Negativo"],
    values: [resumo.positivos, resumo.neutros, resumo.negativos],
    marker: { colors: ["#00ba7c", "#ffd400", "#f4212e"] },
    insidetextfont: { color: ["#ffffff", "#0f1419", "#ffffff"] },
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
  const valor = Math.max(-100, Math.min(100, Number(indice) || 0));
  const inicioAtivo = Math.min(0, valor);
  const fimAtivo = Math.max(0, valor);

  const steps = [
    { range: [-100, -5], color: "rgba(244, 33, 46, 0.16)" },
    { range: [-5, 5], color: "rgba(255, 212, 0, 0.16)" },
    { range: [5, 100], color: "rgba(0, 186, 124, 0.16)" },
  ];

  if (fimAtivo > inicioAtivo) {
    steps.push({ range: [inicioAtivo, fimAtivo], color: corSentimento });
  }

  const dados = [{
    type: "indicator",
    mode: "gauge+number",
    value: valor,
    number: { font: { color: "#e7e9ea", size: 34 } },
    gauge: {
      axis: {
        range: [-100, 100],
        tickmode: "array",
        tickvals: [-100, -50, 0, 50, 100],
        ticktext: ["-100", "-50", "0", "+50", "+100"],
        tickcolor: "#e7e9ea",
        tickfont: { color: "#8b98a5", size: 11 },
      },
      bar: { color: "rgba(0, 0, 0, 0)", thickness: 0 },
      bgcolor: "transparent",
      borderwidth: 1,
      bordercolor: "#2f3336",
      steps,
      threshold: {
        line: { color: "#ffffff", width: 3 },
        thickness: 0.85,
        value: valor,
      },
    },
  }];

  const layout = {
    paper_bgcolor: "transparent",
    font: { color: "#e7e9ea" },
    margin: { t: 30, b: 14, l: 48, r: 48 },
    height: 220,
  };

  desenharGraficoPlotly(idDiv, dados, layout);
}

// ---------------------------------------------------------------------
// navegação entre seções/abas e histórico do navegador
// ---------------------------------------------------------------------

function mostrarSecao(nome, opcoes = {}) {
  const { atualizarHistorico = true, topico = null } = opcoes;

  document.getElementById("secao-emalta").classList.toggle("oculto", nome !== "emalta");
  document.getElementById("secao-detalhe").classList.toggle("oculto", nome !== "detalhe");
  document.getElementById("secao-paravoce").classList.toggle("oculto", nome !== "paravoce");

  const emAba = nome === "emalta" || nome === "paravoce";
  const abaEmAlta = document.getElementById("aba-emalta");
  const abaParaVoce = document.getElementById("aba-paravoce");
  abaEmAlta.classList.toggle("ativa", emAba && nome === "emalta");
  abaParaVoce.classList.toggle("ativa", emAba && nome === "paravoce");
  abaEmAlta.setAttribute("aria-selected", String(emAba && nome === "emalta"));
  abaParaVoce.setAttribute("aria-selected", String(emAba && nome === "paravoce"));

  document.querySelectorAll(".item-nav[data-nav]").forEach((link) => {
    link.classList.toggle("ativo", link.dataset.nav === nome);
  });

  if (atualizarHistorico && window.history && window.history.pushState) {
    let url = "/";
    if (nome === "paravoce") {
      url = "/paravoce";
    } else if (nome === "detalhe" && topico) {
      url = `/?topico=${encodeURIComponent(topico)}`;
    }
    const estadoAtual = window.history.state || {};
    if (estadoAtual.secao !== nome || estadoAtual.topico !== topico) {
      window.history.pushState({ secao: nome, topico }, "", url);
    }
  }
}

// ---------------------------------------------------------------------
// Para Você: compor, listar e apagar tweets (localStorage)
// ---------------------------------------------------------------------

function carregarMeusTweets() {
  try {
    const bruto = localStorage.getItem(CHAVE_LOCALSTORAGE);
    const dados = JSON.parse(bruto || "[]");
    return Array.isArray(dados) ? dados : [];
  } catch {
    return [];
  }
}

function salvarMeusTweets(tweets) {
  try {
    localStorage.setItem(CHAVE_LOCALSTORAGE, JSON.stringify(tweets));
  } catch {
    mostrarErroGlobal("Não foi possível salvar o tweet localmente (armazenamento cheio ou bloqueado).");
  }
}

function renderizarMeusTweets() {
  const tweets = carregarMeusTweets();
  const lista = document.getElementById("lista-meus-tweets");
  lista.textContent = "";

  tweets
    .slice()
    .reverse()
    .forEach((tweet) => {
      const cartao = renderizarCartaoTweet(
        {
          iniciais: "EU",
          nome_exibicao: "Você",
          handle: "@voce",
          tempo: formatarTempoRelativo(tweet.criadoEm),
          texto: tweet.texto,
          faixa: tweet.faixa,
          confianca: tweet.confianca,
          explicacao: tweet.explicacao || [],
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
        x: { beginAtZero: true, ticks: { color: "#8b98a5", precision: 0, stepSize: 1 }, grid: { color: "#2f3336" }, border: { display: false } },
        y: { ticks: { color: "#e7e9ea" }, grid: { display: false }, border: { display: false } },
      },
    },
  };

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
  ocultarErroGlobal();

  try {
    const resposta = await fetch("/classify", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ texto }),
    });

    if (!resposta.ok) {
      const erroDados = await resposta.json().catch(() => ({}));
      throw new Error(erroDados.erro || `Erro HTTP ${resposta.status}`);
    }

    const dados = await resposta.json();
    const tweets = carregarMeusTweets();
    tweets.push({
      id: Date.now(),
      criadoEm: Date.now(),
      texto,
      faixa: dados.faixa,
      confianca: dados.confianca,
      probabilidade_positiva: dados.probabilidade_positiva,
      explicacao: dados.explicacao || [],
    });
    salvarMeusTweets(tweets);

    campo.value = "";
    atualizarContadorCaracteres();
    renderizarMeusTweets();
  } catch (erro) {
    mostrarErroGlobal(erro.message || "Não foi possível classificar seu tweet agora.");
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

  const params = new URLSearchParams(window.location.search);
  const topicoUrl = params.get("topico");
  if (topicoUrl) {
    abrirTopico(topicoUrl, { atualizarHistorico: false });
  } else {
    const secaoInicial = abaInicial === "paravoce" ? "paravoce" : "emalta";
    mostrarSecao(secaoInicial, { atualizarHistorico: false });
    if (window.history && window.history.replaceState) {
      window.history.replaceState({ secao: secaoInicial, topico: null }, "", window.location.pathname);
    }
  }

  document.getElementById("aba-emalta").addEventListener("click", () => mostrarSecao("emalta"));
  document.getElementById("aba-paravoce").addEventListener("click", () => mostrarSecao("paravoce"));
  document.getElementById("botao-voltar").addEventListener("click", () => mostrarSecao("emalta"));
  document.getElementById("botao-fechar-erro").addEventListener("click", ocultarErroGlobal);

  document.querySelectorAll(".item-nav[data-nav]").forEach((link) => {
    link.addEventListener("click", (evento) => {
      evento.preventDefault();
      mostrarSecao(link.dataset.nav === "paravoce" ? "paravoce" : "emalta");
    });
  });

  window.addEventListener("popstate", (evento) => {
    const estado = evento.state;
    if (estado && estado.secao === "detalhe" && estado.topico) {
      abrirTopico(estado.topico, { atualizarHistorico: false });
    } else if (estado && estado.secao === "paravoce") {
      mostrarSecao("paravoce", { atualizarHistorico: false });
    } else {
      const p = new URLSearchParams(window.location.search).get("topico");
      if (p) {
        abrirTopico(p, { atualizarHistorico: false });
      } else {
        mostrarSecao(window.location.pathname === "/paravoce" ? "paravoce" : "emalta", { atualizarHistorico: false });
      }
    }
  });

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

  document.querySelectorAll(".chip-exemplo").forEach((chip) => {
    chip.addEventListener("click", () => {
      campoCompor.value = chip.dataset.exemplo || "";
      atualizarContadorCaracteres();
      campoCompor.focus();
    });
  });

  atualizarContadorCaracteres();
  renderizarMeusTweets();
}

document.addEventListener("DOMContentLoaded", inicializar);
