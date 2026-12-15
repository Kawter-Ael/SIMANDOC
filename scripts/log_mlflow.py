"""Importer uniquement les métriques agrégées dans un serveur MLflow local.
Aucun SDK requis dans l'environnement MaintiDoc. Exécution depuis le PC hôte.
"""
import argparse
import http.client
import json
import math
from pathlib import Path
from time import time
from urllib.parse import urlencode

SFT = ('json_valid', 'status_correct', 'citations_valid', 'reference_f1', 'answer_f1', 'exact_match')
RAG = {'Recall@5': 'recall_at_5', 'nDCG@5': 'ndcg_at_5', 'MRR@10': 'mrr_at_10'}
MAX_BYTES = 10 * 1024 * 1024


def number(value, low=0, high=1):
    if type(value) not in (int, float) or not low <= value <= high or not math.isfinite(value):
        raise ValueError('Métrique hors limites ou absente.')
    return value


def count(value, low=0, high=1000000):
    if type(value) is not int:
        raise ValueError('Effectif invalide.')
    return number(value, low, high)


def boolean(value):
    if type(value) is not bool:
        raise ValueError('Paramètre booléen attendu.')
    return str(value).lower()


def project_report(kind, data):
    """Liste blanche de valeurs numériques. Ne jamais transmettre rows ou texte libre."""
    if not isinstance(data, dict):
        raise ValueError('Rapport JSON attendu.')
    params = {'report_type': kind}
    metrics = {}
    if kind == 'rag':
        n = count(data['n'], 1, 50)
        params.update(n=str(n), ocr=boolean(data['ocr']), rerank=boolean(data['rerank']))
        metrics = {target: number(data['metrics'][source]) for source, target in RAG.items()}
        metrics['cases_with_errors'] = count(data['cases_with_errors'], 0, n)
    elif kind == 'agent':
        n = count(data['n'], 1, 18)
        params['n'] = str(n)
        rows = data['rows']
        if not isinstance(rows, list) or len(rows) != n:
            raise ValueError('Nombre de scénarios incohérent.')
        status = [count(r['Statut correct'], 0, 1) for r in rows]
        if not math.isclose(sum(status) / n, number(data['status_accuracy'])):
            raise ValueError('Conformité du statut incohérente.')
        metrics['status_accuracy'] = sum(status) / n
        metrics['mean_latency_seconds'] = sum(number(r['Durée (s)'], 0, 86400) for r in rows) / n
    elif kind == 'sft':
        n = count(data['n'], 44, 44)
        params.update(n=str(n), evaluation='provided_evidence_paired', model_identity='not_attested_by_export')
        selected = [r for r in data['summary'] if r['groupe'] == 'ensemble']
        if len(selected) != len(SFT) or {r['metrique'] for r in selected} != set(SFT):
            raise ValueError('Comparaison globale incomplète.')
        for r in selected:
            count(r['n'], n, n)
            b, a = number(r['avant']), number(r['apres'])
            if not math.isclose(number(r['delta'], -1, 1), a - b, abs_tol=1e-9):
                raise ValueError('Delta incohérent.')
            name = r['metrique']
            metrics.update({name+'_before': b, name+'_after': a, name+'_delta': a-b})
    elif kind == 'monitoring':
        if data['scope'] != 'current_audit_tail':
            raise ValueError('Périmètre du journal invalide.')
        n = count(data['n'])
        params['scope'] = 'current_audit_tail'
        metrics = {s+'_count': count(data['statuses'][s], 0, n) for s in ('success', 'denied', 'error')}
        if sum(metrics.values()) != n:
            raise ValueError('Totaux incohérents.')
        metrics['event_count'] = n
    else:
        raise ValueError('Type de rapport inconnu.')
    return params, metrics


class ApiError(RuntimeError):
    def __init__(self, status, code):
        super().__init__(f'MLflow HTTP {status}')
        self.code = code


def request(method, endpoint, data=None):
    # Adresse fixe: ni proxy, ni redirection, ni transfert vers un service externe.
    conn = http.client.HTTPConnection('127.0.0.1', 5000, timeout=10)
    try:
        body = json.dumps(data, allow_nan=False).encode() if data is not None else None
        conn.request(method, '/api/2.0/mlflow/' + endpoint, body, {'Content-Type': 'application/json'})
        response = conn.getresponse()
        raw = response.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise RuntimeError('Réponse MLflow trop volumineuse.')
        try:
            obj = json.loads(raw)
        except ValueError:
            obj = {}
        if not 200 <= response.status < 300:
            raise ApiError(response.status, obj.get('error_code') if isinstance(obj, dict) else None)
        if not isinstance(obj, dict):
            raise RuntimeError('Réponse MLflow invalide.')
        return obj
    finally:
        conn.close()


def log_report(kind, data, api=request):
    params, metrics = project_report(kind, data)
    name = 'MaintiDoc_SAN_' + kind
    endpoint = 'experiments/get-by-name?' + urlencode({'experiment_name': name})
    try:
        experiment = api('GET', endpoint)['experiment']['experiment_id']
    except ApiError as e:
        if e.code != 'RESOURCE_DOES_NOT_EXIST':
            raise
        try:
            experiment = api('POST', 'experiments/create', {'name': name})['experiment_id']
        except ApiError as conflict:
            if conflict.code != 'RESOURCE_ALREADY_EXISTS':
                raise
            experiment = api('GET', endpoint)['experiment']['experiment_id']
    now = int(time() * 1000)
    run = api('POST', 'runs/create', {'experiment_id': experiment, 'start_time': now,
                                     'run_name': kind + '_evaluation'})['run']['info']['run_id']
    try:
        api('POST', 'runs/log-batch', {'run_id': run,
             'params': [{'key': k, 'value': v} for k, v in params.items()],
             'metrics': [{'key': k, 'value': v, 'timestamp': now, 'step': 0} for k, v in metrics.items()]})
        api('POST', 'runs/update', {'run_id': run, 'status': 'FINISHED', 'end_time': int(time()*1000)})
    except Exception:
        try:
            api('POST', 'runs/update', {'run_id': run, 'status': 'FAILED', 'end_time': int(time()*1000)})
        except Exception:
            pass
        raise
    return run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kind', required=True, choices=('rag', 'agent', 'sft', 'monitoring'))
    p.add_argument('--report', required=True, type=Path)
    p.add_argument('--dry-run', action='store_true', help='Vérifier localement, sans serveur ni écriture')
    args = p.parse_args()
    try:
        with args.report.open('rb') as f:
            raw = f.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES:
            raise ValueError('Rapport trop volumineux.')
        data = json.loads(raw)
        params, metrics = project_report(args.kind, data)
        if args.dry_run:
            print(json.dumps({'params': params, 'metrics': metrics}, indent=2))
        else:
            print('MLflow run:', log_report(args.kind, data))
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, http.client.HTTPException) as error:
        # Ne pas afficher de contenu du rapport ou de réponse distante.
        p.exit(1, 'Import refusé ou serveur indisponible (' + type(error).__name__ + ').\n')


if __name__ == '__main__':
    main()
