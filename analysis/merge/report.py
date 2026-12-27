"""Build the report from audited data. Use --preview to render a subset during review."""
from argparse import ArgumentParser
from pathlib import Path

from book import Book, MD, PDF, CHAPTERS
from opening import opening
import changes
import crossdoc
import groupdoc
import factdoc
import extrapages
import clockdoc
import rowdoc
import vectordoc
import lmdoc
import transferdoc
import linkeddoc
import transportdoc
import site_time_doc
import positiondoc
import prefixdoc
import latergriddoc
import interventiondoc
import scopecases
import nmsdoc
import rankdoc
import detectdoc
import capdoc
import heapdoc
import trafficdoc
import frameworkdoc
import burstdoc
import fwgeodoc
import fwbranchdoc
import biasdoc
import warperdoc
import vtracedoc
import shiftdoc
import taildoc
import launchdoc
import wandoc
import radixdoc
import warpdoc
import ggmldoc
import appenddoc
import routingdoc
import routeddoc
import w8doc
import requestdoc
import prefilldoc
import longdoc
import geometrydoc
import topkdoc
import boundsdoc
import reviewdoc
import timelinedoc
import admissiondoc
import suitedoc
import ortdoc
import rollbackdoc
import zoodoc
import granuledoc
import atendoc
import flatdoc
import checkpointdoc
import familydoc
import costdoc
import lanedoc
import gateextension
import recurrencedoc
import deploydoc
import flashdoc
import backenddoc
import headdoc
import mixdoc
import fixdoc
import d4doc
import warningdoc
import deploymentbudgetdoc
import softdoc
import scoredoc
import sparsedoc
import snapdoc
import packingdoc
import dispatchdoc
import chaindoc
import orderdoc
import actualdoc
import alertdoc
import retentiondoc
import widthdoc
import augmentdoc
import neighborsdoc
import lightdoc
import unitdoc
import tripletsdoc
import publisheddoc
import consumerdoc
import listdoc
import reviewtestdoc
import guarddoc
import records, rqgit, testing, matched, historical, scopes, airdoc, controldoc, indexdoc, sitedoc, kvdoc, logicdoc
from typeset import render


def compile_book():
    b = Book()
    conclusion = "**模型影响。** 同一实现有时只在一个分支回归。需要核实模型实际采用的路径、基线时间和调用次数。"
    opening(b, conclusion)
    changes.frame(b)
    changes.cases(b)
    transportdoc.matched(b)
    controldoc.precision(b)
    records.records(b)
    rqgit.history(b)
    rqgit.replication(b)
    radixdoc.evidence(b)
    warpdoc.study(b)
    ggmldoc.study(b)
    topkdoc.native(b)
    suitedoc.evidence(b)
    suitedoc.reversal(b)
    suitedoc.comparison(b)
    suitedoc.costs(b)
    suitedoc.ties(b)
    ortdoc.study(b)
    atendoc.frame(b)
    atendoc.results(b)
    lanedoc.frame(b)
    gateextension.evidence(b,"lanes")
    deploydoc.frame(b)
    gateextension.evidence(b,"lm")
    reviewdoc.public(b)
    frameworkdoc.main(b)
    neighborsdoc.focus(b)
    lightdoc.panel(b)
    lightdoc.clocks(b)
    burstdoc.main(b)
    nmsdoc.study(b)
    rankdoc.full(b)
    heapdoc.full(b)
    detectdoc.results(b)
    capdoc.full(b)
    reviewtestdoc.trace(b)
    reviewtestdoc.top_p(b)
    reviewtestdoc.reductions(b)
    extrapages.reduction(b)
    admissiondoc.history(b)
    admissiondoc.anchors(b)
    admissiondoc.inventory(b)
    alertdoc.main(b)
    alertdoc.criteria(b)
    alertdoc.precision(b)
    retentiondoc.full(b)
    admissiondoc.accounts(b)
    admissiondoc.pilot_exclusions(b)
    timelinedoc.discussion(b)
    admissiondoc.tags(b)
    matched.sensitivity(b)
    matched.later(b)
    widthdoc.main(b)
    augmentdoc.focus(b)
    augmentdoc.details(b)
    neighborsdoc.balanced(b)
    neighborsdoc.allocation_details(b)
    neighborsdoc.screening(b)
    neighborsdoc.real(b)
    lightdoc.budget(b)
    tripletsdoc.matched(b)
    tripletsdoc.compare(b)
    tripletsdoc.ledger(b)
    tripletsdoc.transitions(b)
    widthdoc.details(b)
    testing.opportunities(b)
    testing.testing(b)
    burstdoc.budget(b)
    actualdoc.orders(b)
    actualdoc.context(b)
    ggmldoc.budget(b)
    ortdoc.budget(b)
    atendoc.budgets(b)
    admissiondoc.frontier(b)
    admissiondoc.expense(b)
    recurrencedoc.main(b)
    flatdoc.budget(b)
    sparsedoc.grouping(b)
    chaindoc.main(b)
    orderdoc.main(b)
    scopes.mechanism(b)
    crossdoc.grids(b)
    latergriddoc.full(b)
    interventiondoc.full(b)
    lightdoc.matched(b)
    lightdoc.submission(b)
    lightdoc.preceding(b)
    unitdoc.control(b)
    unitdoc.generalize(b)
    unitdoc.contrast(b)
    listdoc.cases(b)
    neighborsdoc.guard_page(b)
    radixdoc.mechanism(b)
    radixdoc.scaled_tests(b)
    warpdoc.mechanism(b)
    topkdoc.mechanism(b)
    topkdoc.submit(b)
    ortdoc.controls(b)
    rollbackdoc.mechanism(b)
    granuledoc.mechanism(b)
    gateextension.matched(b,"lanes")
    lanedoc.distribution(b)
    gateextension.matched(b,"lm")
    sparsedoc.counts(b)
    snapdoc.main(b)
    sparsedoc.assignment_controls(b)
    packingdoc.main(b)
    atendoc.offsets(b)
    flatdoc.census(b)
    checkpointdoc.mapping(b)
    softdoc.method(b)
    softdoc.effects(b)
    softdoc.tradeoffs(b)
    historical.locality(b)
    groupdoc.mechanism(b)
    if frameworkdoc.ready():
        frameworkdoc.matched(b)
        burstdoc.host(b)
        fwgeodoc.geometry(b)
        fwbranchdoc.section(b)
        biasdoc.section(b)
        warperdoc.section(b)
        vtracedoc.section(b)
        shiftdoc.section(b)
        launchdoc.section(b)
        taildoc.section(b)
    boundsdoc.section(b)
    factdoc.evidence(b)
    guarddoc.method(b)
    guarddoc.joint(b)
    kvdoc.method(b)
    kvdoc.mixed(b)
    kvdoc.precision(b)
    prefilldoc.mechanism(b)
    longdoc.mechanism(b)
    geometrydoc.width(b)
    flashdoc.kernels(b)
    backenddoc.split(b)
    headdoc.heads(b)
    headdoc.numerical(b)
    fixdoc.recovery(b)
    fixdoc.grid(b)
    d4doc.trace(b)
    appenddoc.measure(b)
    appenddoc.sensitivity(b)
    airdoc.mechanism(b)
    rowdoc.study(b)
    indexdoc.mechanism(b)
    indexdoc.grid(b)
    indexdoc.ownership(b)
    indexdoc.iterator(b)
    logicdoc.experiment(b)
    controldoc.host(b)
    vectordoc.original(b)
    extrapages.split(b)
    routingdoc.public(b)
    routingdoc.controlled(b)
    routingdoc.tie(b)
    routeddoc.replay(b)
    routeddoc.routed(b)
    sparsedoc.assignment(b)
    dispatchdoc.main(b)
    controldoc.moe(b)
    scopecases.projection(b)
    extrapages.nf4(b)
    clockdoc.matched(b)
    clockdoc.controls(b)
    clockdoc.module(b)
    unitdoc.consumer(b)
    unitdoc.layout(b)
    lightdoc.real_scores(b)
    lightdoc.forecast(b)
    controldoc.tail(b)
    scopes.models(b)
    zoodoc.reach(b)
    zoodoc.matches(b)
    zoodoc.decoder(b)
    zoodoc.split(b)
    zoodoc.repair(b)
    flatdoc.main(b)
    familydoc.main(b)
    costdoc.main(b)
    checkpointdoc.models(b)
    softdoc.deployment(b)
    scoredoc.main(b)
    guarddoc.deployment(b)
    guarddoc.deployment_results(b)
    sparsedoc.inference(b)
    snapdoc.gat(b)
    transferdoc.synthesize(b)
    linkeddoc.steps(b)
    linkeddoc.different(b)
    historical.decisions(b)
    publisheddoc.chain(b)
    publisheddoc.coverage(b)
    publisheddoc.grouping(b)
    publisheddoc.layout(b)
    publisheddoc.layout_check(b)
    publisheddoc.policy(b)
    consumerdoc.coverage(b)
    consumerdoc.complement(b)
    consumerdoc.scope_checks(b)
    consumerdoc.opportunities(b)
    consumerdoc.warning(b)
    sitedoc.gn(b)
    prefixdoc.primary(b)
    prefixdoc.details(b)
    scopecases.placement(b)
    sitedoc.adoption(b)
    sitedoc.int8(b)
    w8doc.cases(b)
    site_time_doc.predict(b)
    lmdoc.swiglu(b)
    lmdoc.choices(b)
    sitedoc.awq(b)
    kvdoc.model(b)
    requestdoc.timing(b)
    prefilldoc.models(b)
    longdoc.models(b)
    backenddoc.path(b)
    backenddoc.prefill(b)
    backenddoc.decode(b)
    appenddoc.stacks(b)
    airdoc.model(b)
    indexdoc.model(b)
    indexdoc.iterator_model(b)
    wandoc.model(b)
    positiondoc.section(b)
    warningdoc.dichotomy(b)
    deploymentbudgetdoc.full(b)
    mixdoc.composition(b)
    trafficdoc.full(b)
    interventiondoc.overview(b)
    scopes.hardware(b)
    scopes.rebuild(b)
    backenddoc.controls(b)
    ggmldoc.audit(b)
    # Keep each group of bookmarks contiguous, including audit pages emitted
    # by model studies and mechanism checks introduced with study designs.
    rank={key:i for i,key in enumerate(CHAPTERS)}
    b.pages.sort(key=lambda p:rank[p.chapter])
    return b


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--preview", type=Path, help="Save a review copy and one PNG per page here")
    parser.add_argument("--only", nargs="+")
    parser.add_argument("--lenient", action="store_true", help="Show layout issues in a review copy")
    parser.add_argument("--markdown", action="store_true", help="Skip PDF creation")
    args = parser.parse_args()
    if args.only or args.lenient:
        assert args.preview
    book = compile_book()
    if args.only:
        wanted = set(args.only)
        assert not wanted-book.seen
        book.pages = [p for p in book.pages if p.key in wanted]
        book.seen = {p.key for p in book.pages}
    folder = args.preview
    book.save(folder/MD.name if folder else MD)
    if not args.markdown:
        render(book, folder/PDF.name if folder else PDF, proof=folder, strict=not args.lenient)
