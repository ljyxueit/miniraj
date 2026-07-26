import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak

def generate_pdf(output_path):
    doc = SimpleDocTemplate(output_path, pagesize=A4)
    styles = getSampleStyleSheet()
    chi = ParagraphStyle('ChineseBody', parent=styles['Normal'], fontSize=11, leading=16, spaceAfter=6)
    h1 = ParagraphStyle('ChineseTitle', parent=styles['Heading1'], fontSize=18, spaceAfter=12, spaceBefore=20)
    h2 = ParagraphStyle('ChineseH2', parent=styles['Heading2'], fontSize=14, spaceAfter=8, spaceBefore=16)
    
    content = []
    content.append(Paragraph('2024\u5e74\u5ea6\u4f01\u4e1a\u8fd0\u8425\u5206\u6790\u62a5\u544a', h1))
    content.append(Spacer(1, 12))
    content.append(Paragraph(
        '\u672c\u62a5\u544a\u5bf9\u516c\u53f8\u57282024\u5e74\u5ea6\u7684\u8fd0\u8425\u60c5\u51b5\u8fdb\u884c\u5168\u9762\u5206\u6790\uff0c\u6db5\u76d6\u6536\u5165\u6982\u51b5\u3001\u5e02\u573a\u5206\u5e03\u3001'
        '\u4ea7\u54c1\u8868\u73b0\u53ca\u672a\u6765\u5c55\u671b\u7b49\u65b9\u9762\u3002\u6570\u636e\u6765\u6e90\u4e8e\u516c\u53f8\u5185\u90e8ERP\u7cfb\u7edf\u53ca\u7b2c\u4e09\u65b9\u5e02\u573a\u8c03\u7814\u673a\u6784\u3002', chi))
    content.append(Paragraph('\u4e00\u3001\u6536\u5165\u6982\u51b5', h2))
    content.append(Paragraph(
        '2024\u5e74\u516c\u53f8\u5b9e\u73b0\u603b\u6536\u5165\u7ea6873\u4e07\u5143\uff0c\u540c\u6bd4\u589e\u957f23.5%\u3002\u5176\u4e2d\u7b2c\u56db\u5b63\u5ea6\u8868\u73b0\u6700\u4e3a\u7a81\u51fa\uff0c'
        '\u5355\u5b63\u6536\u5165\u8fbe310\u4e07\u5143\uff0c\u521b\u5386\u53f2\u65b0\u9ad8\u3002\u4ece\u6536\u5165\u6784\u6210\u6765\u770b\uff0c\u6838\u5fc3\u4ea7\u54c1\u7ebf\u8d21\u732e\u4e86\u603b\u6536\u5165\u768468%\uff0c'
        '\u65b0\u5174\u4e1a\u52a1\u677f\u5757\u5360\u6bd4\u63d0\u5347\u81f322%\uff0c\u5176\u4f59\u4e3a\u6280\u672f\u670d\u52a1\u6536\u5165\u3002', chi))
    
    table_data = [
        ['\u5b63\u5ea6', '\u6536\u5165(\u4e07\u5143)', '\u540c\u6bd4\u589e\u957f', '\u5360\u6bd4'],
        ['Q1', '120', '15.2%', '13.7%'],
        ['Q2', '245', '28.6%', '28.1%'],
        ['Q3', '198', '19.4%', '22.7%'],
        ['Q4', '310', '32.1%', '35.5%'],
        ['\u5408\u8ba1', '873', '23.5%', '100%'],
    ]
    t = Table(table_data, colWidths=[80, 80, 80, 80])
    t.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#4A90D9')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('BACKGROUND', (0, 5), (-1, 5), colors.HexColor('#E8F0FE')),
    ]))
    content.append(t)
    content.append(Paragraph('\u4e8c\u3001\u5e02\u573a\u5206\u5e03', h2))
    content.append(Paragraph(
        '\u4ece\u533a\u57df\u5e02\u573a\u6765\u770b\uff0c\u56fd\u5185\u5e02\u573a\u4ecd\u4e3a\u6536\u5165\u4e3b\u529b\uff0c\u5360\u6bd4\u7ea665%\u3002\u6d77\u5916\u5e02\u573a\u589e\u957f\u8fc5\u901f\uff0c'
        '\u4e1c\u5357\u4e9a\u548c\u6b27\u6d32\u5e02\u573a\u540c\u6bd4\u589e\u957f\u5206\u522b\u8fbe\u523042%\u548c35%\uff0c\u6210\u4e3a\u65b0\u7684\u589e\u957f\u5f15\u64ce\u3002', chi))
    
    content.append(PageBreak())
    content.append(Paragraph('\u4e09\u3001\u4ea7\u54c1\u8868\u73b0', h2))
    content.append(Paragraph(
        '\u6838\u5fc3\u4ea7\u54c1A\u7cfb\u5217\u5168\u5e74\u6536\u5165467\u4e07\u5143\uff0c\u540c\u6bd4\u589e\u957f18%\u3002\u65b0\u4ea7\u54c1B\u7cfb\u5217\u81eaQ2\u4e0a\u5e02\u4ee5\u6765\uff0c'
        '\u7d2f\u8ba1\u6536\u5165\u8fbe215\u4e07\u5143\uff0c\u5e02\u573a\u53cd\u54cd\u826f\u597d\u3002', chi))
    
    chart_path = os.path.join(os.path.dirname(output_path), 'chart_revenue.png')
    if os.path.exists(chart_path):
        img = Image(chart_path, width=400, height=270)
        content.append(img)
    content.append(Paragraph(
        '\u4e0a\u56fe\u5c55\u793a\u4e862024\u5e74\u5404\u5b63\u5ea6\u6536\u5165\u53d8\u5316\u8d8b\u52bf\u3002Q2\u548cQ4\u51fa\u73b0\u660e\u663e\u589e\u957f\u5cf0\u8c37\uff0c'
        '\u5176\u4e2dQ4\u8fbe\u5230\u5168\u5e74\u6700\u9ad8\u70b9\u3002', chi))
    
    content.append(Paragraph('\u56db\u3001\u672a\u6765\u5c55\u671b', h2))
    content.append(Paragraph(
        '\u5c55\u671b2025\u5e74\uff0c\u516c\u53f8\u8ba1\u5212\uff1a1\uff09\u52a0\u5927\u7814\u53d1\u6295\u5165\uff0c\u9884\u8ba1\u7814\u53d1\u8d39\u7528\u540c\u6bd4\u589e\u957f30%\uff1b'
        '2\uff09\u62d3\u5c55\u4e1c\u5357\u4e9a\u5e02\u573a\uff0c\u76ee\u6807\u6d77\u5916\u6536\u5165\u5360\u6bd4\u63d0\u5347\u81f340%\u3002', chi))
    
    doc.build(content)
    print(f'PDF generated: {output_path}')

generate_pdf('data/sample_report.pdf')
