"""Source-attributed EN/FR/DE/ES policy exercises and C1 equivalence scoring."""

from __future__ import annotations

import itertools
from collections import defaultdict
from dataclasses import dataclass

from policyforge.eval.b1 import exact_value, prepare_amendment
from policyforge.eval.compile import compiler_prompt, extract_program
from policyforge.rules import same_output
from policyforge.world.types import Amendment, CasePair, Field, PolicyVersion

from .consensus import Rejected, verified_outputs
from .sources import Firewall, check_firewall, eurlex_url

LANGUAGES = ("EN", "FR", "DE", "ES")
EU_REUSE = "EU-reuse-2011/833/EU"


@dataclass(frozen=True)
class Exercise:
    id: str
    kind: str
    sources: tuple[tuple[str, str], ...]
    license: str
    version_basis: str
    fields: tuple[Field, ...]
    values: tuple[tuple, ...]
    outputs: tuple
    expressions: tuple[str, str]
    prose: tuple[tuple[str, str], ...]


def _numeric(name: str, description: str, unit: str) -> Field:
    return Field(name, "int", description, unit=unit)


def _flag(name: str, description: str) -> Field:
    return Field(name, "bool", description)


EXERCISES = (
    Exercise(
        "air-compensation", "exception", (("32004R0261", "7(1)–(2)"),), EU_REUSE, "base-and-reduction",
        (_numeric("distance", "Great-circle distance to the relevant final destination", "km"),
         _flag("intra_eu", "Flight within the Community"), _flag("rerouted", "Qualifying alternative flight offered"),
         _numeric("arrival_delay", "Alternative arrival minus the booked arrival", "minutes")),
        ((1499, 1500, 1501, 3499, 3500, 3501), (False, True), (False, True), (0, 120, 121, 180, 181, 240, 241)),
        ("number",),
        ("base", "base // 2 if case['rerouted'] and case['arrival_delay'] <= limit else base"),
        (
            ("For a passenger already eligible for compensation, return €250 up to and including 1,500 km, €400 for longer intra-Community flights or other flights up to and including 3,500 km, and €600 otherwise.",
             "For a passenger already eligible for compensation, start with €250 up to and including 1,500 km, €400 for longer intra-Community flights or other flights up to and including 3,500 km, and €600 otherwise. If a qualifying alternative flight was offered, apply the carrier’s permitted 50% reduction when its arrival is no more than 120, 180 or 240 minutes late respectively. Return euros."),
            ("Pour un passager déjà éligible, verser 250 € jusqu’à 1 500 km inclus, 400 € pour un vol intracommunautaire plus long ou un autre vol jusqu’à 3 500 km inclus, et 600 € dans les autres cas.",
             "Pour un passager déjà éligible, partir de 250 € jusqu’à 1 500 km inclus, de 400 € pour un vol intracommunautaire plus long ou un autre vol jusqu’à 3 500 km inclus, et de 600 € sinon. Si un vol de réacheminement admissible a été proposé, appliquer la réduction autorisée de 50 % lorsque le retard à l’arrivée ne dépasse pas respectivement 120, 180 ou 240 minutes. Renvoyer le montant en euros."),
            ("Entschädigungsberechtigte Fluggäste erhalten bis einschließlich 1.500 km 250 €, bei längeren innergemeinschaftlichen Flügen oder sonstigen Flügen bis einschließlich 3.500 km 400 €, sonst 600 €.",
             "Für entschädigungsberechtigte Fluggäste gelten 250 € bis einschließlich 1.500 km, 400 € bei längeren innergemeinschaftlichen Flügen oder sonstigen Flügen bis einschließlich 3.500 km, sonst 600 €. Wurde ein zulässiger Ersatzflug angeboten, wird die zulässige Kürzung um 50 % angewendet, wenn sich die Ankunft höchstens um 120, 180 beziehungsweise 240 Minuten verzögert. Gib den Eurobetrag zurück."),
            ("Para un pasajero con derecho a compensación, devuelve 250 € hasta 1.500 km inclusive, 400 € para vuelos intracomunitarios más largos u otros vuelos de hasta 3.500 km inclusive y 600 € en los demás casos.",
             "Para un pasajero con derecho a compensación, parte de 250 € hasta 1.500 km inclusive, 400 € para vuelos intracomunitarios más largos u otros vuelos de hasta 3.500 km inclusive y 600 € en los demás casos. Si se ofreció un vuelo alternativo admisible, aplica la reducción permitida del 50 % cuando el retraso de llegada no exceda respectivamente 120, 180 o 240 minutos. Devuelve euros."),
        ),
    ),
    Exercise(
        "rail-self-reroute", "relax", (("32007R1371", "16"), ("32021R0782", "18(1), 18(3)")),
        EU_REUSE, "legislative-succession",
        (_numeric("expected_delay", "Expected delay on arrival at final destination", "minutes"),
         _numeric("elapsed", "Time since the relevant scheduled departure", "minutes"),
         _flag("offered_in_time", "Carrier communicated a rerouting option within the 100-minute window"),
         Field("mode", "enum", "Alternative public transport mode", ["rail", "coach", "bus", "taxi"])),
        ((59, 60, 61, 120), (98, 99, 100, 101, 120), (False, True), ("rail", "coach", "bus", "taxi")),
        ("allow", "deny"),
        ("'deny'", "'allow' if case['expected_delay'] >= 60 and case['elapsed'] >= 100 and not case['offered_in_time'] and case['mode'] in ('rail', 'coach', 'bus') else 'deny'"),
        (
            ("This test concerns unilateral rerouting without the railway company's consent. The railway company arranges continuation or rerouting in the applicable disruption cases. Deny all unilateral booking requests under this rule.",
             "Without carrier consent, permit a passenger to arrange alternative rail, coach or bus service only if the expected final-arrival delay is at least 60 minutes, 100 minutes have elapsed since the relevant scheduled departure and no rerouting option was communicated within those 100 minutes. Deny otherwise."),
            ("Ce test porte sur le réacheminement à l’initiative du voyageur sans accord de l’entreprise ferroviaire. L’entreprise organise la poursuite du voyage ou le réacheminement dans les situations concernées. Refuser toute réservation unilatérale.",
             "Sans accord du transporteur, autoriser le voyageur à réserver un train, un autocar ou un bus si le retard prévu à destination atteint 60 minutes, si au moins 100 minutes se sont écoulées depuis le départ prévu concerné et si aucune option de réacheminement n’a été communiquée pendant ces 100 minutes. Refuser sinon."),
            ("Geprüft wird die eigenständige Weiterreise ohne Zustimmung des Eisenbahnunternehmens. Bei den erfassten Störungen organisiert das Unternehmen die Weiterfahrt oder die Weiterreise mit geänderter Streckenführung. Eine eigenständige Buchung ist abzulehnen.",
             "Ohne Zustimmung des Beförderers darf der Fahrgast selbst Bahn, Reisebus oder Linienbus buchen, wenn am Ziel mindestens 60 Minuten Verspätung zu erwarten sind, seit der maßgeblichen planmäßigen Abfahrt mindestens 100 Minuten vergangen sind und innerhalb dieser Frist keine Option mitgeteilt wurde. Andernfalls ablehnen."),
            ("Se evalúa el transporte alternativo por iniciativa del pasajero sin consentimiento de la empresa ferroviaria. La empresa organiza la continuación o el transporte alternativo en los supuestos aplicables. Deniega toda reserva unilateral.",
             "Sin consentimiento del transportista, autoriza al pasajero a reservar tren, autocar o autobús si el retraso previsto en el destino final es de al menos 60 minutos, han pasado 100 minutos desde la salida programada pertinente y no se comunicó ninguna opción en ese plazo. Deniega en los demás casos."),
        ),
    ),
    Exercise(
        "consumer-withdrawal", "exception", (("32011L0083", "9(1), 16(e)"),), EU_REUSE, "base-and-exception",
        (_numeric("elapsed_days", "Days since possession, with the possession day numbered zero", "days"),
         _flag("sealed_hygiene", "Goods were sealed because they are unsuitable for return for health or hygiene reasons"),
         _flag("unsealed", "The consumer opened the seal after delivery")),
        ((0, 1, 2, 5, 8, 12, 13, 14, 15, 16), (False, True), (False, True)), ("allow", "deny"),
        ("'allow' if case['elapsed_days'] <= 14 else 'deny'",
         "'allow' if case['elapsed_days'] <= 14 and not (case['sealed_hygiene'] and case['unsealed']) else 'deny'"),
        (
            ("For otherwise eligible distance-sale goods, allow withdrawal through day 14 after possession. After that day, deny.",
             "For otherwise eligible distance-sale goods, allow withdrawal through day 14 after possession. Deny if goods sealed for health or hygiene reasons were unsealed after delivery, or if the deadline has passed."),
            ("Pour les biens par ailleurs éligibles vendus à distance, accepter la rétractation jusqu’au quatorzième jour suivant la prise de possession. Passé ce délai, refuser.",
             "Pour les biens par ailleurs éligibles vendus à distance, accepter la rétractation jusqu’au quatorzième jour suivant la prise de possession. Refuser si le sceau de biens scellés pour des raisons de santé ou d’hygiène a été ouvert après la livraison, ou si le délai est dépassé."),
            ("Bei ansonsten erfassten Fernabsatzwaren ist der Widerruf bis zum 14. Tag nach Besitzerlangung zulässig. Danach ablehnen.",
             "Bei ansonsten erfassten Fernabsatzwaren ist der Widerruf bis zum 14. Tag nach Besitzerlangung zulässig. Ablehnen, wenn aus Gesundheits- oder Hygienegründen versiegelte Waren nach Lieferung entsiegelt wurden oder die Frist abgelaufen ist."),
            ("Para bienes de venta a distancia que cumplen los demás requisitos, autoriza el desistimiento hasta el día 14 posterior a la toma de posesión. Deniega después.",
             "Para bienes de venta a distancia que cumplen los demás requisitos, autoriza el desistimiento hasta el día 14 posterior a la toma de posesión. Deniega si los bienes precintados por motivos sanitarios o de higiene se desprecintaron tras la entrega o si venció el plazo."),
        ),
    ),
    Exercise(
        "gdpr-breach-notice", "exception", (("32016R0679", "33(1)"),), EU_REUSE, "base-and-exception",
        (_flag("unlikely_risk", "Breach unlikely to pose a risk to individual rights and freedoms"),
         _numeric("elapsed_hours", "Hours since controller became aware", "hours")),
        ((False, True), (0, 4, 12, 24, 48, 60, 71, 72, 73, 80, 100, 144)),
        ("notify", "notify_with_reasons", "no_notice"),
        ("'notify_with_reasons' if case['elapsed_hours'] > 72 else 'notify'",
         "'no_notice' if case['unlikely_risk'] else ('notify_with_reasons' if case['elapsed_hours'] > 72 else 'notify')"),
        (
            ("The controller promptly notifies the supervisory authority of every personal-data breach. Return notify_with_reasons if notification occurs more than 72 hours after awareness, otherwise notify.",
             "A controller need not notify the supervisory authority if a personal-data breach is unlikely to risk individuals’ rights or freedoms. Return no_notice in that case. Otherwise notify promptly and return notify_with_reasons if more than 72 hours have elapsed since awareness, or notify otherwise."),
            ("Le responsable notifie rapidement chaque violation de données personnelles à l’autorité de contrôle. Renvoyer notify_with_reasons si plus de 72 heures se sont écoulées depuis la prise de connaissance, sinon notify.",
             "Le responsable est dispensé de notifier une violation à l’autorité de contrôle si celle-ci présente un risque peu probable pour les droits ou libertés des personnes. Renvoyer no_notice dans ce cas. Sinon, notifier rapidement et renvoyer notify_with_reasons après plus de 72 heures depuis la prise de connaissance, ou notify dans les autres cas."),
            ("Der Verantwortliche meldet jede Verletzung personenbezogener Daten unverzüglich der Aufsicht. Bei mehr als 72 Stunden seit Bekanntwerden lautet das Ergebnis notify_with_reasons, sonst notify.",
             "Ist ein Risiko für die Rechte oder Freiheiten natürlicher Personen unwahrscheinlich, braucht der Verantwortliche den Vorfall nicht der Aufsicht zu melden. Gib no_notice aus. Sonst unverzüglich melden und bei mehr als 72 Stunden seit Bekanntwerden notify_with_reasons, andernfalls notify ausgeben."),
            ("El responsable notifica sin demora cada violación de datos personales a la autoridad de control. Devuelve notify_with_reasons si han pasado más de 72 horas desde que tuvo conocimiento y notify en otro caso.",
             "No se exige notificar a la autoridad de control una violación de datos personales si es improbable que entrañe un riesgo para los derechos o las libertades de las personas. Devuelve no_notice en ese caso. De lo contrario, notifica sin demora y devuelve notify_with_reasons si han pasado más de 72 horas desde que se conoció la violación, o notify en otro caso."),
        ),
    ),
    Exercise(
        "gdpr-fine-ceiling", "override", (("32016R0679", "83(4)–(5)"),), EU_REUSE, "base-and-higher-tier",
        (_numeric("turnover", "Previous financial year's total worldwide annual turnover", "million EUR"),
         _flag("higher_tier", "Infringement in Article 83(5) rather than Article 83(4)")),
        ((0, 50, 100, 249, 250, 499, 500, 501, 750, 1000), (False, True)), ("number",),
        ("max(10, case['turnover'] * 0.02)",
         "max(20, case['turnover'] * 0.04) if case['higher_tier'] else max(10, case['turnover'] * 0.02)"),
        (
            ("For the undertaking, cap the administrative fine at the greater of €10 million and 2% of the previous financial year’s worldwide annual turnover. Return millions of euros.",
             "For the undertaking, use the greater of €10 million and 2% of the previous financial year’s worldwide annual turnover as the fine cap. For a higher-tier infringement, substitute €20 million and 4%, again taking the greater amount. Return millions of euros."),
            ("Pour une entreprise, plafonner l’amende administrative au plus élevé de 10 millions d’euros et de 2 % du chiffre d’affaires annuel mondial de l’exercice précédent. Renvoyer des millions d’euros.",
             "Pour une entreprise, le plafond est le plus élevé de 10 millions d’euros et de 2 % du chiffre d’affaires annuel mondial de l’exercice précédent. En cas d’infraction de la catégorie supérieure, prendre le plus élevé de 20 millions d’euros et de 4 %. Renvoyer des millions d’euros."),
            ("Die Obergrenze für das Bußgeld eines Unternehmens ist der höhere Wert aus 10 Mio. Euro und 2 % des weltweiten Jahresumsatzes des vorangegangenen Geschäftsjahres. Gib Millionen Euro aus.",
             "Die Obergrenze für das Bußgeld eines Unternehmens ist der höhere Wert aus 10 Mio. Euro und 2 % des weltweiten Jahresumsatzes des vorangegangenen Geschäftsjahres. Für Verstöße der höheren Stufe gilt der höhere Wert aus 20 Mio. Euro und 4 %. Gib Millionen Euro aus."),
            ("Para la empresa, el tope de la multa es el mayor de 10 millones de euros y el 2 % del volumen de negocio anual mundial del ejercicio anterior. Devuelve millones de euros.",
             "Para la empresa, el tope de la multa es el mayor de 10 millones de euros y el 2 % del volumen de negocio anual mundial del ejercicio anterior. Para infracciones de categoría superior, toma el mayor de 20 millones de euros y el 4 %. Devuelve millones de euros."),
        ),
    ),
    Exercise(
        "ai-log-minimum", "override", (("32024R1689", "26(6)"),), EU_REUSE, "base-and-override",
        (_numeric("purpose_minimum", "Log retention period required by the intended purpose", "months"),
         _numeric("legal_period", "Overriding period under other applicable EU or national law; zero means absent", "months")),
        ((1, 2, 3, 4, 5, 6, 7, 8, 12), (0, 1, 3, 6, 9, 12)), ("number",),
        ("max(6, case['purpose_minimum'])", "case['legal_period'] or max(6, case['purpose_minimum'])"),
        (
            ("For automatically generated high-risk AI logs under the deployer’s control, return the retention period in months. Use the period appropriate to the intended purpose, with a minimum of six months.",
             "For automatically generated high-risk AI logs under the deployer’s control, return the retention period in months. An overriding period under applicable EU or national law takes priority when supplied. Otherwise use the period appropriate to the intended purpose, with a minimum of six months."),
            ("Pour les journaux automatiques d’une IA à haut risque sous le contrôle du déployeur, renvoyer la durée de conservation en mois. Retenir la durée adaptée à la finalité prévue, avec un minimum de six mois.",
             "Pour les journaux automatiques d’une IA à haut risque sous le contrôle du déployeur, renvoyer la durée de conservation en mois. Appliquer en priorité toute durée dérogatoire fixée par le droit de l’Union ou le droit national. À défaut, retenir la durée adaptée à la finalité prévue, avec un minimum de six mois."),
            ("Für automatisch erzeugte Protokolle einer Hochrisiko-KI unter Kontrolle des Betreibers gilt die dem vorgesehenen Zweck angemessene Aufbewahrungsdauer, mindestens sechs Monate. Gib Monate aus.",
             "Für automatisch erzeugte Protokolle einer Hochrisiko-KI unter Kontrolle des Betreibers gilt vorrangig eine abweichende Frist aus anwendbarem Unions- oder nationalem Recht. Sonst gilt die dem vorgesehenen Zweck angemessene Dauer, mindestens sechs Monate. Gib Monate aus."),
            ("Para registros automáticos de una IA de alto riesgo bajo el control del responsable del despliegue, usa el plazo de conservación adecuado al fin previsto, con un mínimo de seis meses. Devuelve meses.",
             "Para registros automáticos de una IA de alto riesgo bajo el control del responsable del despliegue, aplica primero cualquier plazo distinto fijado por el Derecho de la Unión o nacional aplicable. En su ausencia, usa el plazo adecuado al fin previsto, con un mínimo de seis meses. Devuelve meses."),
        ),
    ),
    Exercise(
        "fr-overtime-premium", "override",
        (("https://www.legifrance.gouv.fr/codes/article_lc/LEGIARTI000033020341/2025-06-24", "L3121-36"),),
        "Etalab-2.0", "hypothetical-flat-to-statutory",
        (_numeric("overtime_hour", "Ordinal of an overtime hour in a week without a relevant agreement", "hours"),),
        (tuple(range(1, 21)),), ("number",),
        ("25", "25 if case['overtime_hour'] <= 8 else 50"),
        (
            ("Without an applicable agreement, pay a 25% premium for each overtime hour in the week. Return its percentage premium.",
             "Without an applicable agreement, pay a 25% premium on the first eight overtime hours in the week and 50% on subsequent overtime hours. Return the percentage premium for the specified hour."),
            ("En l’absence d’accord applicable, chaque heure supplémentaire de la semaine est majorée de 25 %. Renvoyer le taux en pourcentage.",
             "En l’absence d’accord applicable, majorer de 25 % les huit premières heures supplémentaires de la semaine et de 50 % les suivantes. Renvoyer le taux de l’heure considérée en pourcentage."),
            ("Ohne anwendbare Vereinbarung beträgt der Zuschlag für jede Überstunde der Woche 25 %. Gib den Prozentsatz aus.",
             "Ohne anwendbare Vereinbarung beträgt der Zuschlag für die ersten acht Überstunden der Woche 25 % und für die folgenden 50 %. Gib den Prozentsatz für die angefragte Stunde aus."),
            ("Sin convenio aplicable, corresponde un recargo del 25 % por cada hora extraordinaria semanal. Devuelve el porcentaje.",
             "Sin convenio aplicable, las primeras ocho horas extraordinarias semanales llevan un recargo del 25 % y las siguientes uno del 50 %. Devuelve el porcentaje que corresponde a la hora consultada."),
        ),
    ),
    Exercise(
        "de-partial-leave", "relax",
        (("https://www.gesetze-im-internet.de/burlg/__3.html", "§3"),
         ("https://www.gesetze-im-internet.de/burlg/__5.html", "§5(1)(b)")),
        "DE-official-work-UrhG-5", "hypothetical-no-accrual-to-statutory",
        (_numeric("days_per_week", "Number of working days in a regular week", "days"),
         _numeric("complete_months", "Full employment months at departure before completing the waiting period", "months")),
        ((1, 2, 3, 4, 5, 6), (0, 1, 2, 3, 4, 5)), ("number",),
        ("0", "(case['days_per_week'] * case['complete_months'] + 2) // 3 if (case['days_per_week'] * case['complete_months']) % 3 == 2 else case['days_per_week'] * case['complete_months'] / 3"),
        (
            ("A worker who leaves before completing the qualifying period receives zero days of statutory leave.",
             "A worker who leaves before completing the qualifying period earns one twelfth of four weeks’ statutory leave per full month of employment. Convert weeks to the worker’s regular working days. Round up fractions of at least half a day and retain smaller fractions. Return days."),
            ("Le salarié qui part avant la fin du délai d’acquisition ne reçoit aucun jour de congé légal.",
             "Le salarié qui part avant la fin du délai d’acquisition reçoit, par mois complet d’emploi, un douzième des quatre semaines de congé légal. Convertir les semaines en jours habituellement travaillés. Arrondir à l’entier supérieur dès un demi-jour et conserver les fractions inférieures. Renvoyer des jours."),
            ("Wer vor Ablauf der Wartezeit ausscheidet, bekommt keinen gesetzlichen Urlaub.",
             "Wer vor Ablauf der Wartezeit ausscheidet, erhält je vollem Beschäftigungsmonat ein Zwölftel von vier Wochen gesetzlichem Urlaub. Rechne Wochen in die üblichen Arbeitstage um. Runde Bruchteile ab einem halben Tag auf und lasse kleinere Bruchteile bestehen. Gib Tage aus."),
            ("Quien cesa antes de completar el período de carencia obtiene cero días de vacaciones legales.",
             "Quien cesa antes de completar el período de carencia obtiene por cada mes completo de empleo una doceava parte de cuatro semanas de vacaciones legales. Convierte las semanas en días habituales de trabajo. Redondea al entero superior las fracciones de medio día o más y conserva las menores. Devuelve días."),
        ),
    ),
    Exercise(
        "es-bereavement-leave", "relax",
        (("https://www.boe.es/buscar/act.php?id=BOE-A-2015-11430&p=20230628#art37", "37(3)(b)"),
         ("https://www.boe.es/buscar/doc.php?id=BOE-A-2023-15135", "127(2), 37(3)(b bis)")),
        "ES-official-text-TRLPI-13", "legislative-succession-2023",
        (Field("relation", "enum", "Relationship to the person who died",
               ["spouse", "registered_partner", "first_degree_blood", "second_degree_blood",
                "first_degree_marriage", "second_degree_marriage", "other"]),
         _flag("travel_required", "Travel is necessary because of the death")),
        (("spouse", "registered_partner", "first_degree_blood", "second_degree_blood",
          "first_degree_marriage", "second_degree_marriage", "other"), (False, True)), ("number",),
        ("days if case['relation'] not in ('other', 'registered_partner') else 0",
         "days if case['relation'] != 'other' else 0"),
        (
            ("Paid bereavement leave is two days for a spouse or a relative by blood or marriage through the second degree, plus two days if travel is necessary. Other relationships qualify for zero days.",
             "Paid bereavement leave is two days for a spouse, registered domestic partner, or a relative by blood or marriage through the second degree, plus two days if travel is necessary. Other relationships qualify for zero days."),
            ("Le congé de deuil payé est de deux jours pour le conjoint ou un parent jusqu’au deuxième degré par le sang ou par alliance, plus deux jours si un déplacement est nécessaire. Sinon, accorder zéro jour.",
             "Le congé de deuil payé est de deux jours pour le conjoint, le partenaire déclaré ou un parent jusqu’au deuxième degré par le sang ou par alliance, plus deux jours si un déplacement est nécessaire. Sinon, accorder zéro jour."),
            ("Bezahlter Trauerurlaub umfasst zwei Tage beim Tod des Ehepartners oder eines Verwandten oder Verschwägerten bis zum zweiten Grad, bei notwendiger Reise zwei zusätzliche Tage. Sonst null Tage.",
             "Bezahlter Trauerurlaub umfasst zwei Tage beim Tod des Ehepartners, des eingetragenen Lebenspartners oder eines Verwandten oder Verschwägerten bis zum zweiten Grad, bei notwendiger Reise zwei zusätzliche Tage. Sonst null Tage."),
            ("El permiso retribuido por fallecimiento es de dos días para el cónyuge o un familiar hasta el segundo grado de consanguinidad o afinidad, más dos días si requiere desplazamiento. En los demás casos son cero días.",
             "El permiso retribuido por fallecimiento es de dos días para el cónyuge, la pareja de hecho inscrita o un familiar hasta el segundo grado de consanguinidad o afinidad, más dos días si requiere desplazamiento. En los demás casos son cero días."),
        ),
    ),
)

_SETUP = {
    "air-compensation": "    distance = case['distance']\n"
                        "    base = 250 if distance <= 1500 else (400 if case['intra_eu'] or distance <= 3500 else 600)\n"
                        "    limit = 120 if base == 250 else (180 if base == 400 else 240)\n",
    "es-bereavement-leave": "    days = 4 if case['travel_required'] else 2\n",
}


def build_eu_4lang(firewall: Firewall) -> list[dict]:
    rows = []
    for spec in EXERCISES:
        fields, outputs = list(spec.fields), list(spec.outputs)
        cases = [dict(zip((field.name for field in fields), values, strict=True))
                 for values in itertools.product(*spec.values)]
        sources = ["def decide(case):\n" + _SETUP.get(spec.id, "") + "    return " + expr
                   for expr in spec.expressions]
        first, second = (verified_outputs(program, cases, outputs) for program in sources)
        changed, unchanged = [], []
        for case, old, new in zip(cases, first, second, strict=True):
            (unchanged if same_output(old, new) else changed).append(case)
        if not changed or not unchanged:
            raise ValueError(f"{spec.id} lacks a changed witness or control")
        pairs = []
        for case in changed:
            i = min(range(len(unchanged)), key=lambda index: sum(
                not exact_value(value, unchanged[index][key]) for key, value in case.items()))
            pairs.append(CasePair(case, unchanged[i], "boundary"))
        lineage = f"realpolicy-eu/{spec.id}"
        for language, texts in zip(LANGUAGES, spec.prose, strict=True):
            old, new = (PolicyVersion(text, fields, outputs, program)
                        for text, program in zip(texts, sources, strict=True))
            amendment = Amendment(f"{lineage}/{language.lower()}", spec.id, spec.kind,
                                  old, new, "train", lineage, pairs)
            check_firewall(firewall, amendment=amendment)
            prepare_amendment(amendment)
            citations = [{"url": eurlex_url(ref, language) if ref.startswith("3") else ref, "article": article}
                         for ref, article in spec.sources]
            rows.append({**amendment.to_dict(), "provenance": {
                "dataset": "RealPolicy-EU-4Lang", "language": language, "equivalence_id": lineage,
                "source_url": citations[0]["url"], "citations": citations, "license": spec.license,
                "version_basis": spec.version_basis, "generated_with": ["authored-policyforge-exercises-v1"],
            }})
    return rows


def score_cross_lingual_consistency(rows: list[dict], generate) -> dict:
    """Score strict four-language agreement and separate agreement with the shared oracle."""
    groups = defaultdict(dict)
    for row in rows:
        provenance = row["provenance"]
        group = groups[provenance["equivalence_id"]]
        lang = provenance["language"]
        if lang not in LANGUAGES or lang in group:
            raise ValueError("unexpected or duplicate language")
        group[lang] = Amendment.from_dict(row)
    if not groups or any(group.keys() != set(LANGUAGES) for group in groups.values()):
        raise ValueError("each equivalence group needs EN, FR, DE and ES")
    totals = dict.fromkeys(LANGUAGES, 0)
    consistent = count = invalid = 0
    for group in groups.values():
        anchor = group["EN"]
        cases = [case for pair in anchor.pairs for case in (pair.changed, pair.unchanged)]
        for version_name in ("old", "new"):
            versions = [getattr(group[language], version_name) for language in LANGUAGES]
            version = versions[0]
            if any(group[lang].pairs != anchor.pairs for lang in LANGUAGES) or any(
                (item.schema, item.outputs, item.reference) != (version.schema, version.outputs, version.reference)
                for item in versions
            ):
                raise ValueError("parallel versions must share the same schema, oracle and witnesses")
            expected = verified_outputs(version.reference, cases, version.outputs)
            replies = generate([compiler_prompt(v.compiler_view()) for v in versions])
            answers = []
            for lang, reply in zip(LANGUAGES, replies, strict=True):
                try:
                    decisions = verified_outputs(extract_program(reply), cases, version.outputs)
                except Rejected:
                    invalid += 1
                    decisions = [None] * len(cases)
                answers.append(decisions)
                totals[lang] += sum(exact_value(a, b) for a, b in zip(decisions, expected, strict=True))
            count += len(cases)
            consistent += sum(a is not None and all(exact_value(a, other) for other in (b, c, d))
                              for a, b, c, d in zip(*answers, strict=True))
    return {"groups": len(groups), "version_cases": count, "consistent": consistent,
            "consistency": consistent / count, "invalid_compilations": invalid,
            "oracle_accuracy": {lang: total / count for lang, total in totals.items()}}
