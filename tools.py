import os
from typing import List, Dict, Any
from base import ToolExecutor,login
import serpapi
import requests
from dotenv import load_dotenv

load_dotenv()

dataBase = os.getenv("DATA_BASE")
ifDev = os.getenv("IFDEV","false").lower() == "true"

def search(query: str,) -> str:
    """
    一个基于SerpApi的实战网页搜索引擎工具。
    它会智能地解析搜索结果，优先返回直接答案或知识图谱信息。
    """
    print(f"🔍 正在执行 [SerpApi] 网页搜索: {query}")
    try:
        api_key = os.getenv("SEARCH_API_KEY")
        if not api_key:
            return "错误:SEARCH_API_KEY 未配置。"

        params = {
            "engine": "google",
            "q": query,
            "api_key": api_key,
            "gl": "cn",  # 国家代码
            "hl": "zh-cn", # 语言代码
        }
        
        results = serpapi.search(params)


        # 智能解析:优先寻找最直接的答案
        if "answer_box_list" in results:
            return "\n".join(results["answer_box_list"])
        if "answer_box" in results and "answer" in results["answer_box"]:
            return results["answer_box"]["answer"]
        if "knowledge_graph" in results and "description" in results["knowledge_graph"]:
            return results["knowledge_graph"]["description"]
        if "organic_results" in results and results["organic_results"]:
            # 如果没有直接答案，则返回前三个有机结果的摘要
            snippets = [
                f"[{i+1}] {res.get('title', '')}\n{res.get('snippet', '')}"
                for i, res in enumerate(results["organic_results"][:3])
            ]
            if ifDev:
                print("🔎 搜索结果原始数据:")
                print(snippets)
            return "\n\n".join(snippets)
        
        return f"对不起，没有找到关于 '{query}' 的信息。"

    except Exception as e:
        print(f"搜索时发生错误: {e}")
        return f"搜索时发生错误: {e}"
#————————————————————————————————————————————————1————————————————————————————————————————————————————————————————
def getOrderList( param: str) -> str:
    """
    获取订单列表的工具函数。
    参数param: 查询参数字符串，例如 "or_code=Order-00003"
    """
    print("📋 正在获取订单列表...")
    try:
        token = login()
        if not token:
            print("错误:无法获取登录token。")
            return "错误:无法获取登录token。"

        headers = {"Authorization": token}
        response = requests.get(f"{dataBase}/system/order/list?{param}", headers=headers, timeout=10)
        
        response.raise_for_status()

        orders = response.json()
        if orders.get("code") == 200 and "data" in orders:
            if ifDev:
                print("📦 订单列表原始数据:")
                print(orders["data"])
            return f"订单列表: {orders['data']}"
        else:
            print("获取订单列表失败，响应数据:", orders)
            return f"获取订单列表失败: {orders}"

    except Exception as e:
        print(f"获取订单列表时发生错误: {e}")
        return f"获取订单列表时发生错误: {e}"
    
def getOrderDemand( code: str) -> str:
    """
    获取订单产品需求详情的工具函数。
    参数code: 订单编码字符串
    """
    print(f"📋 正在获取订单需求详情，订单编码: {code} ...")
    try:
        token = login()
        if not token:
            return "错误:无法获取登录token。"

        headers = {"Authorization": token}
        response = requests.get(f"{dataBase}/system/orderDemand/list?{code}", headers=headers, timeout=10)
        response.raise_for_status()

        demand = response.json()
        if demand.get("code") == 200 and "data" in demand:
            if ifDev:
                print("📦 订单需求详情原始数据:")
                print(demand["data"])
            return f"订单需求详情: {demand['data']}"
        else:
            return f"获取订单需求详情失败: {demand}"

    except Exception as e:
        print(f"获取订单需求详情时发生错误: {e}")
        return f"获取订单需求详情时发生错误: {e}"


def getEquipmentModel(code: str) -> str:
    """
    获取设备型号详情的工具函数。
    参数code: 设备型号编码字符串,为空则全部查询
    """
    print(f"📋 正在获取设备型号详情，设备型号编码: {code} ...")
    try:
        token = login()
        if not token:
            return "错误:无法获取登录token。"

        headers = {"Authorization": token}
        response = requests.get(f"{dataBase}/system/equipmentModel/?em_code={code}", headers=headers, timeout=10)
        response.raise_for_status()

        equipmentModel = response.json()
        if equipmentModel.get("code") == 200 and "data" in equipmentModel:
            if ifDev:
                print("📦 设备型号详情原始数据:")
                print(equipmentModel["data"])
            return f"设备型号详情: {equipmentModel['data']}"
        else:
            return f"获取设备型号详情失败: {equipmentModel}"

    except Exception as e:
        print(f"获取设备型号详情时发生错误: {e}")
        return f"获取设备型号详情时发生错误: {e}"

def getEquipmentOperation(code: str) -> str:
    """
    获取设备操作详情的工具函数。
    参数code: 设备操作编码字符串,为空则全部查询
    """
    print(f"📋 正在获取设备操作详情，设备操作编码: {code} ...")
    try:
        token = login()
        if not token:
            return "错误:无法获取登录token。"

        headers = {"Authorization": token}
        response = requests.get(f"{dataBase}/system/equipmentOperation/?eo_code={code}", headers=headers, timeout=10)
        response.raise_for_status()

        equipmentOperation = response.json()
        if equipmentOperation.get("code") == 200 and "data" in equipmentOperation:
            if ifDev:
                print("📦 设备操作详情原始数据:")
                print(equipmentOperation["data"])
            return f"设备操作详情: {equipmentOperation['data']}"
        else:
            return f"获取设备操作详情失败: {equipmentOperation}"

    except Exception as e:
        print(f"获取设备操作详情时发生错误: {e}")
        return f"获取设备操作详情时发生错误: {e}"

def icesEquipmentOperationStepPrev():
    """
    获取跨轮前序步骤。
    """
    print(f"📋 正在获取工序上一步骤 ...")
    try:
        token = login()
        if not token:
            return "错误:无法获取登录token。"

        headers = {"Authorization": token}
        response = requests.get(f"{dataBase}/system/icesEquipmentOperationStepPrev/list", headers=headers, timeout=10)
        response.raise_for_status()

        processStepPrevRound = response.json()
        if processStepPrevRound.get("code") == 200 and "data" in processStepPrevRound:
            if ifDev:
                print("📦 工序上一步骤原始数据:")
                print(processStepPrevRound["data"])
            return f"工序上一步骤: {processStepPrevRound['data']}"
        else:
            return f"获取工序上一步骤失败: {processStepPrevRound}"

    except Exception as e:
        print(f"获取工序上一步骤时发生错误: {e}")
        return f"获取工序上一步骤时发生错误: {e}"

#————————————————————————————————————————————————2————————————————————————————————————————————————————————————————
def getManufacturePlan(code: str) -> str:
    """
    获取生产计划详情的工具函数。
    参数code: 生产计划编码字符串,为空则全部查询
    """
    print(f"📋 正在获取生产计划详情，生产计划编码: {code} ...")
    try:
        token = login()
        if not token:
            return "错误:无法获取登录token。"

        headers = {"Authorization": token}
        response = requests.get(f"{dataBase}/system/manufacturePlan/?mp_code={code}", headers=headers, timeout=10)
        response.raise_for_status()

        manufacturePlan = response.json()
        if manufacturePlan.get("code") == 200 and "data" in manufacturePlan:
            if ifDev:
                print("📦 生产计划详情原始数据:")
                print(manufacturePlan["data"])
            return f"生产计划详情: {manufacturePlan['data']}"
        else:
            return f"获取生产计划详情失败: {manufacturePlan}"
    except Exception as e:
        print(f"获取生产计划详情时发生错误: {e}")
        return f"获取生产计划详情时发生错误: {e}"
    


def getMaterial(code: str) -> str:
    """
    获取物料详情的工具函数。
    参数code: 物料编码字符串,为空则全部查询
    """
    print(f"📋 正在获取物料详情，物料编码: {code} ...")
    try:
        token = login()
        if not token:
            return "错误:无法获取登录token。"

        headers = {"Authorization": token}
        response = requests.get(f"{dataBase}/system/material/?mss_code={code}", headers=headers, timeout=10)
        response.raise_for_status()

        material = response.json()
        if material.get("code") == 200 and "data" in material:
            if ifDev:
                print("📦 物料详情原始数据:")
                print(material["data"])
            return f"物料详情: {material['data']}"
        else:
            return f"获取物料详情失败: {material}"

    except Exception as e:
        print(f"获取物料详情时发生错误: {e}")
        return f"获取物料详情时发生错误: {e}"
    
def getProduct(code: str) -> str:
    """
    获取产品详情的工具函数。
    参数code: 产品编码字符串,为空则全部查询
    """
    print(f"📋 正在获取产品详情，产品编码: {code} ...")
    try:
        token = login()
        if not token:
            return "错误:无法获取登录token。"

        headers = {"Authorization": token}
        response = requests.get(f"{dataBase}/system/product/?pr_code={code}", headers=headers, timeout=10)
        response.raise_for_status()

        product = response.json()
        if product.get("code") == 200 and "data" in product:
            if ifDev:
                print("📦 产品详情原始数据:")
                print(product["data"])
            return f"产品详情: {product['data']}"
        else:
            return f"获取产品详情失败: {product}"

    except Exception as e:
        print(f"获取产品详情时发生错误: {e}")
        return f"获取产品详情时发生错误: {e}"

#-————————————————————————————————————————————————3————————————————————————————————————————————————————————————————


def getManufactureTask(code: str) -> str:
    """
    获取生产任务详情的工具函数。
    参数code: 生产任务编码字符串,为空则全部查询
    """
    print(f"📋 正在获取生产任务详情，生产任务编码: {code} ...")
    try:
        token = login()
        if not token:
            return "错误:无法获取登录token。"

        headers = {"Authorization": token}
        response = requests.get(f"{dataBase}/system/manufactureTask/?mt_code={code}", headers=headers, timeout=10)
        response.raise_for_status()

        manufactureTask = response.json()
        if manufactureTask.get("code") == 200 and "data" in manufactureTask:
            if ifDev:
                print("📦 生产任务详情原始数据:")
                print(manufactureTask["data"])
            return f"生产任务详情: {manufactureTask['data']}"
        else:
            return f"获取生产任务详情失败: {manufactureTask}"

    except Exception as e:
        print(f"获取生产任务详情时发生错误: {e}")
        return f"获取生产任务详情时发生错误: {e}"


def getProcess(code: str) -> str:
    """
    获取工序详情的工具函数。
    参数code: 工序编码字符串,为空则全部查询
    """
    print(f"📋 正在获取工序详情，工序编码: {code} ...")
    try:
        token = login()
        if not token:
            return "错误:无法获取登录token。"

        headers = {"Authorization": token}
        response = requests.get(f"{dataBase}/system/process/?pr_code={code}", headers=headers, timeout=10)
        response.raise_for_status()

        process = response.json()
        if process.get("code") == 200 and "data" in process:
            if ifDev:
                print("📦 工序详情原始数据:")
                print(process["data"])
            return f"工序详情: {process['data']}"
        else:
            return f"获取工序详情失败: {process}"

    except Exception as e:
        print(f"获取工序详情时发生错误: {e}")
        return f"获取工序详情时发生错误: {e}"

#————————————————————————————————————————————————4————————————————————————————————————————————————————————————————


def getexpection():
    """
    获取异常列表的工具函数。
    """
    print(f"📋 正在获取异常列表 ...")
    try:
        token = login()
        if not token:
            return "错误:无法获取登录token。"

        headers = {"Authorization": token}
        response = requests.get(f"{dataBase}/system/expection/list", headers=headers, timeout=10)
        response.raise_for_status()

        expection = response.json()
        if expection.get("code") == 200 and "data" in expection:
            if ifDev:
                print("📦 异常列表原始数据:")
                print(expection["data"])
            return f"异常列表: {expection['data']}"
        else:
            return f"获取异常列表失败: {expection}"

    except Exception as e:
        print(f"获取异常列表时发生错误: {e}")
        return f"获取异常列表时发生错误: {e}"





toolExecutor = ToolExecutor()

# 注册搜索工具
search_description = "一个网页搜索引擎。当你需要回答关于时事、事实以及在你的知识库中找不到的信息时，应使用此工具。"
toolExecutor.registerTool("Search", search_description, search)

# 注册订单列表工具
getOrderList_description = "获取订单列表。参数param为查询参数字符串，例如 'or_code=Order-00003'。"
toolExecutor.registerTool("GetOrderList", getOrderList_description, getOrderList)

# 注册订单需求详情工具
getOrderDemand_description = "获取订单产品需求详情。参数code为订单编码字符串。"
toolExecutor.registerTool("GetOrderDemand", getOrderDemand_description, getOrderDemand)

# 注册设备状态工具
getequipmentStatus_description = "获取设备状态详情。参数code为设备编码字符串。"
toolExecutor.registerTool("GetEquipmentStatus", getequipmentStatus_description, getequipmentStatus)

# 注册物料详情工具
getMaterial_description = "获取物料详情。参数code为物料编码字符串，为空则全部查询。"
toolExecutor.registerTool("GetMaterial", getMaterial_description, getMaterial)

# 注册产品详情工具
getProduct_description = "获取产品详情。参数code为产品编码字符串，为空则全部查询。"
toolExecutor.registerTool("GetProduct", getProduct_description, getProduct)

# 注册异常列表工具
getexpection_description = "获取异常列表，无需参数。"
toolExecutor.registerTool("GetExpection", getexpection_description, getexpection)

# 注册设备型号详情工具
getEquipmentModel_description = "获取设备型号详情。参数code为设备型号编码字符串，为空则全部查询。"
toolExecutor.registerTool("GetEquipmentModel", getEquipmentModel_description, getEquipmentModel)

# 注册设备操作详情工具
getEquipmentOperation_description = "获取设备操作详情。参数code为设备操作编码字符串，为空则全部查询。"
toolExecutor.registerTool("GetEquipmentOperation", getEquipmentOperation_description, getEquipmentOperation)

# 注册跨轮前序步骤工具
icesEquipmentOperationStepPrev_description = "获取跨轮前序步骤，无需参数。"
toolExecutor.registerTool("GetIcesEquipmentOperationStepPrev", icesEquipmentOperationStepPrev_description, icesEquipmentOperationStepPrev)

# 注册生产计划详情工具
getManufacturePlan_description = "获取生产计划详情。参数code为生产计划编码字符串，为空则全部查询。"
toolExecutor.registerTool("GetManufacturePlan", getManufacturePlan_description, getManufacturePlan)

# 注册工序详情工具
getProcess_description = "获取工序详情。参数code为工序编码字符串，为空则全部查询。"
toolExecutor.registerTool("GetProcess", getProcess_description, getProcess)

# 注册生产任务详情工具
getManufactureTask_description = "获取生产任务详情。参数code为生产任务编码字符串，为空则全部查询。"
toolExecutor.registerTool("GetManufactureTask", getManufactureTask_description, getManufactureTask)



if __name__=="__main__":

    getOrderList("or_code=Order-00003")